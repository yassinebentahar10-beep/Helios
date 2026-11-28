"""
Générateur de vidéos TikTok avec Helios.

Pipeline :
  1. Génère une vidéo verticale avec Helios (texte -> vidéo, ou image -> vidéo).
  2. Recadre / agrandit au format TikTok 1080x1920 (9:16).
  3. Ajoute un texte (sous-titre / accroche) optionnel.
  4. Ajoute une musique optionnelle (bouclée / coupée à la durée de la vidéo).

Exemples :
  # Une vidéo de 10 s
  python tiktok_helios.py --prompt "A golden retriever surfing a big wave at sunset..." \
      --caption "POV : ton chien est meilleur que toi au surf 🏄"

  # Plusieurs vidéos à la suite (une ligne = une vidéo, "prompt | texte")
  python tiktok_helios.py --prompts_file example/tiktok_prompts.txt --music musique.mp3

  # Image -> vidéo
  python tiktok_helios.py --image photo.jpg --prompt "The person turns and smiles at the camera"

  # Carte graphique < 80 Go
  python tiktok_helios.py --prompt "..." --low_vram

  # Retraiter une vidéo existante (sans GPU) : format 9:16 + texte + musique
  python tiktok_helios.py --postprocess_only ma_video.mp4 --caption "Texte" --music son.mp3
"""

import argparse
import os
import re
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont


TIKTOK_W, TIKTOK_H = 1080, 1920

DEFAULT_NEGATIVE = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
)
VERTICAL_HINT = " Vertical portrait framing, the main subject is centered in the frame."


# --------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Créer des vidéos TikTok avec Helios")

    src = p.add_argument_group("Contenu")
    src.add_argument("--prompt", type=str, help="Description de la vidéo (en anglais de préférence, très détaillée).")
    src.add_argument("--prompts_file", type=str, help="Fichier texte : une vidéo par ligne, format 'prompt | texte'.")
    src.add_argument("--image", type=str, help="Image de départ (mode image -> vidéo).")
    src.add_argument("--caption", type=str, default=None, help="Texte affiché sur la vidéo.")
    src.add_argument("--music", type=str, default=None, help="Fichier audio (mp3, wav, m4a...) à ajouter.")
    src.add_argument("--postprocess_only", type=str, default=None,
                     help="Vidéo existante à convertir au format TikTok (pas de génération, pas de GPU).")

    gen = p.add_argument_group("Génération")
    gen.add_argument("--model", type=str, default="BestWishYsh/Helios-Distilled",
                     help="Helios-Distilled (rapide, défaut), Helios-Mid ou Helios-Base.")
    gen.add_argument("--duration", type=float, default=10.0, help="Durée en secondes (défaut 10).")
    gen.add_argument("--fps", type=int, default=24)
    gen.add_argument("--gen_width", type=int, default=384, help="Largeur générée (multiple de 64).")
    gen.add_argument("--gen_height", type=int, default=640, help="Hauteur générée (multiple de 64).")
    gen.add_argument("--seed", type=int, default=42, help="-1 = aléatoire.")
    gen.add_argument("--negative_prompt", type=str, default=DEFAULT_NEGATIVE)
    gen.add_argument("--no_vertical_hint", action="store_true", help="Ne pas ajouter l'indice de cadrage vertical.")
    gen.add_argument("--low_vram", action="store_true", help="Déchargement CPU pour cartes < 80 Go (plus lent).")
    gen.add_argument("--compile", action="store_true", help="torch.compile (plus rapide après la 1re vidéo).")

    out = p.add_argument_group("Sortie")
    out.add_argument("--output_folder", type=str, default="./output_tiktok")
    out.add_argument("--font", type=str, default=None, help="Police .ttf pour le texte.")
    out.add_argument("--font_size", type=int, default=72)
    out.add_argument("--caption_position", type=float, default=0.22,
                     help="Position verticale du texte (0 = haut, 1 = bas). Défaut 0.22, hors interface TikTok.")
    out.add_argument("--music_volume", type=float, default=1.0)
    out.add_argument("--crf", type=int, default=18, help="Qualité H.264 (plus bas = meilleur, 18 recommandé).")
    return p.parse_args()


# --------------------------------------------------------------------------------------
# Génération Helios
# --------------------------------------------------------------------------------------
def load_pipeline(args):
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch n'est pas installé : lancez d'abord `bash install.sh` sur une machine avec GPU NVIDIA.")

    from helios.diffusers_version.pipeline_helios_diffusers import HeliosPipeline
    from helios.diffusers_version.scheduling_helios_diffusers import HeliosScheduler
    from helios.diffusers_version.transformer_helios_diffusers import HeliosTransformer3DModel
    from helios.modules.helios_kernels import (
        replace_all_norms_with_flash_norms,
        replace_rmsnorm_with_fp32,
        replace_rope_with_flash_rope,
    )

    from diffusers.models import AutoencoderKLWan

    if not torch.cuda.is_available():
        raise SystemExit("Aucun GPU CUDA détecté : Helios (14B) nécessite une carte NVIDIA. "
                         "Utilisez --postprocess_only pour simplement convertir une vidéo existante.")
    if args.low_vram and args.compile:
        raise SystemExit("--low_vram et --compile ne peuvent pas être utilisés ensemble.")

    dtype = torch.bfloat16
    transformer = HeliosTransformer3DModel.from_pretrained(args.model, subfolder="transformer", torch_dtype=dtype)
    if not args.compile:
        transformer = replace_rmsnorm_with_fp32(transformer)
        transformer = replace_all_norms_with_flash_norms(transformer)
        replace_rope_with_flash_rope()

    try:
        if torch.cuda.get_device_capability()[0] >= 9:
            try:
                transformer.set_attention_backend("_flash_3_hub")
            except Exception:
                transformer.set_attention_backend("flash_hub")
        else:
            transformer.set_attention_backend("flash_hub")
    except Exception as e:  # Flash attention indisponible : on garde l'attention par défaut
        print(f"[info] Flash attention indisponible ({e}), attention standard utilisée.")

    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    scheduler = HeliosScheduler.from_pretrained(args.model, subfolder="scheduler")
    pipe = HeliosPipeline.from_pretrained(
        args.model, transformer=transformer, vae=vae, scheduler=scheduler, torch_dtype=dtype
    )

    if args.compile:
        torch.backends.cudnn.benchmark = True
        pipe.text_encoder.compile(mode="max-autotune-no-cudagraphs", dynamic=False)
        pipe.vae.compile(mode="max-autotune-no-cudagraphs", dynamic=False)
        pipe.transformer.compile(mode="max-autotune-no-cudagraphs", dynamic=False)

    if args.low_vram:
        pipe.enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
            record_stream=True,
        )
    else:
        pipe = pipe.to("cuda")
    return pipe


def generate_frames(pipe, args, prompt, seed):
    """Retourne un tableau numpy (F, H, W, 3) float dans [0, 1]."""
    import torch

    from diffusers.utils import load_image

    is_distilled = "distilled" in args.model.lower()
    num_frames = max(33, int(round(args.duration * args.fps)))
    if not args.no_vertical_hint:
        prompt = prompt.rstrip() + VERTICAL_HINT

    image = None
    if args.image:
        image = cover_resize(load_image(args.image).convert("RGB"), args.gen_width, args.gen_height)

    with torch.no_grad():
        out = pipe(
            prompt=prompt,
            negative_prompt=args.negative_prompt,
            height=args.gen_height,
            width=args.gen_width,
            num_frames=num_frames,
            num_inference_steps=50,
            guidance_scale=1.0 if is_distilled else 5.0,
            generator=torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed),
            history_sizes=[16, 2, 1],
            num_latent_frames_per_chunk=9,
            keep_first_frame=True,
            is_enable_stage2=True,
            pyramid_num_inference_steps_list=[2, 2, 2] if is_distilled else [20, 20, 20],
            is_amplify_first_chunk=is_distilled,
            image=image,
        )
    return out.frames[0]


# --------------------------------------------------------------------------------------
# Post-traitement : 9:16, texte, musique
# --------------------------------------------------------------------------------------
def cover_resize(img: Image.Image, w: int, h: int) -> Image.Image:
    """Redimensionne en remplissant tout le cadre (recadrage centré, sans bandes noires)."""
    scale = max(w / img.width, h / img.height)
    nw, nh = max(w, round(img.width * scale)), max(h, round(img.height * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - w) // 2, (nh - h) // 2
    return img.crop((left, top, left + w, top + h))


def find_font(path, size):
    candidates = [path] if path else []
    candidates += [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "DejaVuSans-Bold.ttf",
        "arialbd.ttf",
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except (OSError, TypeError):
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


EMOJI_RE = re.compile(
    "([\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF]"
    "[\uFE0F\u200D\U0001F3FB-\U0001F3FF\u2600-\u27BF\U0001F000-\U0001FAFF]*)"
)
EMOJI_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/noto/NotoColorEmoji.ttf",
    "/System/Library/Fonts/Apple Color Emoji.ttc",
    "C:/Windows/Fonts/seguiemj.ttf",
    "NotoColorEmoji.ttf",
]


def find_emoji_font():
    for path in EMOJI_FONTS:
        for size in (109, 137, 160, 96):  # tailles bitmap supportées selon la police
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return None


def render_emoji(emoji, emoji_font, size):
    """Dessine un émoji couleur à sa taille native puis le met à l'échelle du texte."""
    box = emoji_font.getbbox(emoji)
    w, h = max(1, box[2]), max(1, box[3])
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((0, 0), emoji, font=emoji_font, embedded_color=True)
    img = img.crop(img.getbbox() or (0, 0, w, h))
    ratio = size / max(1, img.height)
    return img.resize((max(1, round(img.width * ratio)), size), Image.LANCZOS)


def make_caption_layer(text, args):
    """Calque RGBA transparent 1080x1920 avec le texte (blanc, contour noir, émojis couleur)."""
    if not text:
        return None
    layer = Image.new("RGBA", (TIKTOK_W, TIKTOK_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = find_font(args.font, args.font_size)
    emoji_font = find_emoji_font()
    if emoji_font is None:  # pas de police emoji : on les retire pour éviter les carrés
        text = re.sub(r"\s+", " ", EMOJI_RE.sub("", text)).strip()

    stroke = max(2, args.font_size // 12)
    emoji_size = int(args.font_size * 0.95)
    gap = args.font_size // 8

    def segments(line):
        return [(s, bool(EMOJI_RE.fullmatch(s))) for s in EMOJI_RE.split(line) if s]

    def width(line):
        return sum(emoji_size + gap if is_e else draw.textlength(s, font=font) for s, is_e in segments(line))

    # Retour à la ligne selon la largeur réelle du texte
    max_w = TIKTOK_W * 0.86
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if cur and width(cand) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)

    line_h = int(args.font_size * 1.25)
    ascent = font.getbbox("Hg")[1]
    y = int(TIKTOK_H * args.caption_position) - (line_h * len(lines)) // 2
    for line in lines:
        x = (TIKTOK_W - width(line)) / 2
        for seg, is_emoji in segments(line):
            if is_emoji:
                em = render_emoji(seg, emoji_font, emoji_size)
                layer.alpha_composite(em, (int(x + gap / 2), int(y + ascent)))
                x += emoji_size + gap
            else:
                draw.text((x, y), seg, font=font, fill="white", stroke_width=stroke, stroke_fill="black")
                x += draw.textlength(seg, font=font)
        y += line_h
    return layer


def to_pil(frame) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
    return Image.fromarray(arr)


def write_tiktok_video(frames, out_path, args, caption=None, music=None, fps=None):
    """Écrit la vidéo finale 1080x1920 H.264 (+ audio AAC si musique)."""
    import imageio.v2 as imageio
    import imageio_ffmpeg

    fps = fps or args.fps
    caption_layer = make_caption_layer(caption, args)
    silent_path = out_path if not music else out_path.replace(".mp4", "_noaudio.mp4")

    writer = imageio.get_writer(
        silent_path, fps=fps, codec="libx264", quality=None, macro_block_size=1, pixelformat="yuv420p",
        ffmpeg_params=["-crf", str(args.crf), "-preset", "medium", "-movflags", "+faststart"],
    )
    n = 0
    for frame in frames:
        img = cover_resize(to_pil(frame), TIKTOK_W, TIKTOK_H)
        if caption_layer is not None:
            img = Image.alpha_composite(img.convert("RGBA"), caption_layer).convert("RGB")
        writer.append_data(np.asarray(img))
        n += 1
    writer.close()

    if music:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", silent_path,
            "-stream_loop", "-1", "-i", music,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-af", f"volume={args.music_volume},afade=t=out:st={max(0, n / fps - 1):.2f}:d=1",
            "-shortest", "-movflags", "+faststart",
            out_path,
        ]
        subprocess.run(cmd, check=True)
        os.remove(silent_path)
    return n


def read_video_frames(path):
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    fps = reader.get_meta_data().get("fps", 24)
    return reader, fps


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def slugify(text, n=40):
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return s[:n] or "video"


def parse_jobs(args):
    jobs = []
    if args.prompts_file:
        with open(args.prompts_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                prompt, _, caption = line.partition("|")
                jobs.append((prompt.strip(), caption.strip() or args.caption))
    elif args.prompt:
        jobs.append((args.prompt, args.caption))
    return jobs


def main():
    args = parse_args()
    os.makedirs(args.output_folder, exist_ok=True)

    if args.postprocess_only:
        reader, fps = read_video_frames(args.postprocess_only)
        base = os.path.splitext(os.path.basename(args.postprocess_only))[0]
        out_path = os.path.join(args.output_folder, f"{base}_tiktok.mp4")
        n = write_tiktok_video(reader, out_path, args, caption=args.caption, music=args.music, fps=fps)
        reader.close()
        print(f"✅ {out_path} ({n} images, {n / fps:.1f} s)")
        return

    jobs = parse_jobs(args)
    if not jobs:
        raise SystemExit("Indiquez --prompt, --prompts_file ou --postprocess_only.")
    for v in (args.gen_width, args.gen_height):
        if v % 64:
            raise SystemExit("--gen_width et --gen_height doivent être des multiples de 64.")

    pipe = load_pipeline(args)
    for i, (prompt, caption) in enumerate(jobs, 1):
        seed = args.seed if args.seed >= 0 else int.from_bytes(os.urandom(4), "little")
        name = f"{int(time.time())}_{i:02d}_{slugify(prompt)}.mp4"
        out_path = os.path.join(args.output_folder, name)
        print(f"\n[{i}/{len(jobs)}] Génération : {prompt[:90]}...")
        t0 = time.time()
        frames = generate_frames(pipe, args, prompt, seed)
        t1 = time.time()
        n = write_tiktok_video(frames, out_path, args, caption=caption, music=args.music)
        print(f"✅ {out_path} — {n} images ({n / args.fps:.1f} s), génération {t1 - t0:.0f} s, "
              f"montage {time.time() - t1:.0f} s, seed {seed}")


if __name__ == "__main__":
    main()
