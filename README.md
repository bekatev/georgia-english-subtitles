# Georgia English Subtitles

Georgian video in. English subtitles out. The app writes the transcript itself.

The live site is [georgia-english-subtitles.vercel.app](https://georgia-english-subtitles.vercel.app). It takes videos up to 500 MB and about an hour, and uses a smaller speech model than the Mac app. Read the lines before you bake them. Baking on the live site is for videos up to about 20 minutes; longer ones can still download the subtitle file.

## On a Mac

You need an Apple Silicon Mac, Python 3.12, and [ffmpeg](https://ffmpeg.org/).

```bash
./start.sh
```

Then open http://127.0.0.1:8765.

The first video downloads the speech and translation models (about 6 GB) into `data/`. Later videos start straight away. Video and speech stay on your Mac.

## What you get

- A video file, an audio recording, or a link
- Editable English lines, timed to the speech
- A `.srt` subtitle file
- A new video with the subtitles burned in

The English is a draft. Read the lines before you bake them into the video.
