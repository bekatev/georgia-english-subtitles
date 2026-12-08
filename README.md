# Targmani

Georgian video in. English subtitles out. The app writes the transcript itself.

Drop in a video or paste a link. Targmani listens to the Georgian speech, translates it to English, and lets you fix any line before the subtitles are burned into the picture. Video and speech stay on your Mac.

## Run it

You need an Apple Silicon Mac, Python 3.12, and [ffmpeg](https://ffmpeg.org/).

```bash
./start.sh
```

Then open http://127.0.0.1:8765.

The first video downloads the speech and translation models (about 6 GB) into `data/`. Later videos start straight away.

## What you get

- A video file, an audio recording, or a link
- Editable English lines, timed to the speech
- A `.srt` subtitle file
- A new video with the subtitles burned in

The English is a draft. Read the lines before you bake them into the video.
