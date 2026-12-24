
#!/usr/bin/env python3
"""
ASCII Media Converter

Compatible with modern Python and Pillow versions.
"""

import os
import argparse
import sys

import numpy as np
import imageio.v2 as imageio
import imageio_ffmpeg

from tqdm import tqdm as ProgressBar
from PIL import Image, ImageFont, ImageDraw


def get_font_bitmaps(fontsize, boldness, reverse, background, chars, font):
    """Generate character bitmaps."""

    bitmaps = {}
    min_width = float('inf')
    min_height = float('inf')

    try:
        font_ttf = ImageFont.truetype(font, size=fontsize)
    except OSError:
        print(f"Font not found: {font}")
        print("Using default Windows Courier New font.")
        font_ttf = ImageFont.truetype(
            "C:/Windows/Fonts/cour.ttf", size=fontsize
        )

    for char in chars:
        if char in bitmaps:
            continue

        bbox = font_ttf.getbbox(char, stroke_width=boldness)

        w = max(1, bbox[2] - bbox[0])
        h = max(1, bbox[3] - bbox[1])

        min_width = min(min_width, w)
        min_height = min(min_height, h)

        image = Image.new(
            'RGB',
            (w, h),
            (background,) * 3
        )

        draw = ImageDraw.Draw(image)

        draw.text(
            (-bbox[0], -bbox[1]),
            char,
            fill=(255 - background,) * 3,
            font=font_ttf,
            stroke_width=boldness,
        )

        bitmap = np.array(image)

        if background == 255:
            np.subtract(255, bitmap, out=bitmap)

        bitmaps[char] = bitmap.astype(np.uint8)

    fonts = [
        bitmaps[char][:int(min_height), :int(min_width)]
        for char in chars
    ]

    fonts.sort(key=lambda x: x.sum(), reverse=not reverse)

    return np.array(fonts)


def draw_ascii(frame, chars, background, clip, monochrome, font_bitmaps, buffer=None):

    fh, fw = font_bitmaps[0].shape[:2]

    oh, ow = frame.shape[:2]

    frame = frame[::fh, ::fw]

    h, w = frame.shape[:2]

    if buffer is None:
        buffer = np.empty(
            (h * fh, w * fw, 3),
            dtype=np.uint16 if len(chars) < 32 else np.uint32
        )

    buffer_view = buffer[:h, :w]

    if len(monochrome) != 0:

        buffer_view[:] = 1

        if background == 255:
            monochrome = 255 - monochrome

        np.multiply(buffer_view, monochrome, out=buffer_view)

    else:

        if background == 255:
            np.subtract(255, frame, out=buffer_view)
        else:
            buffer_view[:] = frame

    colors = (
        buffer_view.repeat(fw, 1)
        .astype(np.uint16, copy=False)
        .repeat(fh, 0)
    )

    buffer_view = buffer_view[..., 0]

    np.sum(
        frame * np.array([3, 4, 1]),
        axis=2,
        dtype=buffer.dtype,
        out=buffer_view
    )

    buffer_view *= len(chars)
    buffer_view >>= 11

    image = (
        font_bitmaps[buffer_view]
        .transpose(0, 2, 1, 3, 4)
        .reshape(h * fh, w * fw, 3)
    )

    if clip:
        colors = colors[:oh, :ow]
        image = image[:oh, :ow]
        buffer = buffer[:oh, :ow]

    np.multiply(image, colors, out=buffer)
    np.floor_divide(buffer, 255, out=buffer)

    buffer = buffer.astype(np.uint8, copy=False)

    if background == 255:
        np.subtract(255, buffer, out=buffer)

    return buffer


def ascii_video(
    filename,
    output,
    chars,
    monochrome,
    fontsize=20,
    boldness=2,
    reverse=False,
    background=255,
    clip=True,
    font='C:/Windows/Fonts/cour.ttf',
    audio=False,
    quality=5,
):

    print("\nProcessing video...")

    font_bitmaps = get_font_bitmaps(
        fontsize, boldness, reverse, background, chars, font
    )

    video = imageio_ffmpeg.read_frames(filename)

    data = next(video)

    w, h = data['size']

    frame_size = (h, w, 3)

    first_frame = np.frombuffer(
        next(video), dtype=np.uint8
    ).reshape(frame_size)

    first_frame = draw_ascii(
        first_frame,
        chars,
        background,
        clip,
        monochrome,
        font_bitmaps
    )

    buffer = np.empty_like(
        first_frame,
        dtype=np.uint16 if len(chars) < 32 else np.uint32
    )

    h, w = first_frame.shape[:2]

    kwargs = {
        'fps': data['fps'],
        'quality': int(min(max(quality, 0), 10))
    }

    if audio:
        kwargs['audio_path'] = filename

    writer = imageio_ffmpeg.write_frames(
        output, (w, h), **kwargs
    )

    writer.send(None)
    writer.send(first_frame)

    total_frames = int(
        data['fps'] * data['duration'] - 0.5
    )

    for frame in ProgressBar(video, total=max(0, total_frames)):

        frame = np.frombuffer(
            frame, dtype=np.uint8
        ).reshape(frame_size)

        ascii_frame = draw_ascii(
            frame,
            chars,
            background,
            clip,
            monochrome,
            font_bitmaps,
            buffer
        )

        writer.send(ascii_frame)

    writer.close()

    print(f"\nVideo saved successfully: {output}")


def ascii_image(
    filename,
    output,
    chars,
    monochrome,
    fontsize=20,
    boldness=2,
    reverse=False,
    background=255,
    clip=True,
    font='C:/Windows/Fonts/cour.ttf',
):

    print("\nProcessing image...")

    image = imageio.imread(filename)

    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

    image = image[:, :, :3]

    font_bitmaps = get_font_bitmaps(
        fontsize, boldness, reverse, background, chars, font
    )

    image = draw_ascii(
        image,
        chars,
        background,
        clip,
        monochrome,
        font_bitmaps
    )

    imageio.imwrite(output, image)

    print(f"\nImage saved successfully: {output}")


def parse_args():

    parser = argparse.ArgumentParser(
        description='ASCII Image and Video Converter'
    )

    parser.add_argument('filename', help='Input image/video file')
    parser.add_argument('output', help='Output image/video file')

    parser.add_argument(
        '-chars', '--characters',
        default='@%#*+=-:. ',
        help='ASCII characters to use'
    )

    parser.add_argument('-r', '--reverse', action='store_true')

    parser.add_argument('-f', '--fontsize', type=int, default=20)

    parser.add_argument('-b', '--bold', type=int, default=2)

    parser.add_argument('-bg', '--background', type=int, default=255)

    parser.add_argument('-m', '--monochrome')

    parser.add_argument('-c', '--clip', action='store_false')

    parser.add_argument(
        '-font', '--font',
        type=str,
        default='C:/Windows/Fonts/cour.ttf'
    )

    parser.add_argument('-a', '--audio', action='store_true')

    parser.add_argument('-q', '--quality', type=int, default=5)

    return parser.parse_args()


def convert_ascii(args, filename, output, chars, monochrome):

    try:
        image = imageio.imread(filename)

        if image.ndim in (2, 3):
            ascii_image(
                filename,
                output,
                chars,
                monochrome,
                args.fontsize,
                args.bold,
                args.reverse,
                args.background,
                args.clip,
                args.font
            )
            return

    except Exception:
        pass

    ascii_video(
        filename,
        output,
        chars,
        monochrome,
        args.fontsize,
        args.bold,
        args.reverse,
        args.background,
        args.clip,
        args.font,
        args.audio,
        args.quality
    )


def main():

    args = parse_args()

    if args.fontsize <= 0:
        sys.exit("Error: Font size must be greater than zero.")

    if args.bold < 0:
        sys.exit("Error: Boldness cannot be negative.")

    if args.background not in [0, 255]:
        sys.exit("Error: Background must be 0 or 255.")

    if not args.characters:
        sys.exit("Error: Provide at least one ASCII character.")

    chars = np.array(list(args.characters))

    monochrome = np.array(
        list(map(int, args.monochrome.split(',')))
        if args.monochrome else [],
        dtype=np.uint16
    )

    if len(monochrome) not in (0, 3):
        sys.exit("Error: Monochrome must contain R,G,B values.")

    if len(monochrome) == 3 and np.any(monochrome > 255):
        sys.exit("Error: RGB values must be between 0 and 255.")

    if not os.path.exists(args.filename):
        sys.exit(f"Error: Input file not found: {args.filename}")

    try:

        if os.path.isdir(args.filename):

            os.makedirs(args.output, exist_ok=True)

            files = os.listdir(args.filename)

            for filename in ProgressBar(files):

                path = os.path.join(args.filename, filename)
                output = os.path.join(args.output, filename)

                try:
                    convert_ascii(args, path, output, chars, monochrome)
                except Exception as e:
                    print(f"\nSkipping {filename}: {e}")

        else:

            convert_ascii(
                args,
                args.filename,
                args.output,
                chars,
                monochrome
            )

    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
