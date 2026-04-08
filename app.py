import os
import re
import tempfile
import logging

from flask import Flask, render_template, request, jsonify

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

YOUTUBE_PATTERNS = [
    r'(?:https?://)?(?:www\.)?youtube\.com/watch\?(?:.*&)?v=([a-zA-Z0-9_-]{11})',
    r'(?:https?://)?(?:www\.)?youtu\.be/([a-zA-Z0-9_-]{11})',
    r'(?:https?://)?(?:www\.)?youtube\.com/embed/([a-zA-Z0-9_-]{11})',
    r'(?:https?://)?(?:www\.)?youtube\.com/shorts/([a-zA-Z0-9_-]{11})',
]


def extract_youtube_id(url):
    for pattern in YOUTUBE_PATTERNS:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def get_youtube_transcript(video_id):
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api._errors import (
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable,
    )

    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        return transcript_list, None
    except (TranscriptsDisabled, NoTranscriptFound):
        # Try any available transcript including auto-generated
        try:
            all_transcripts = YouTubeTranscriptApi.list_transcripts(video_id)
            # Prefer manually created, fall back to generated
            for t in all_transcripts:
                fetched = t.fetch()
                return fetched, None
        except Exception as inner_e:
            return None, str(inner_e)
    except VideoUnavailable:
        return None, "Video is unavailable."
    except Exception as e:
        return None, str(e)


def detect_platform(url):
    url_lower = url.lower()
    if 'youtube.com' in url_lower or 'youtu.be' in url_lower:
        return 'YouTube'
    if 'facebook.com' in url_lower or 'fb.watch' in url_lower or 'fb.com' in url_lower:
        return 'Facebook'
    if 'tiktok.com' in url_lower:
        return 'TikTok'
    if 'twitter.com' in url_lower or 'x.com' in url_lower:
        return 'Twitter/X'
    if 'instagram.com' in url_lower:
        return 'Instagram'
    if 'vimeo.com' in url_lower:
        return 'Vimeo'
    if 'twitch.tv' in url_lower:
        return 'Twitch'
    if 'reddit.com' in url_lower:
        return 'Reddit'
    return 'Unknown Platform'


def transcribe_audio_with_whisper(audio_path, model_size='base'):
    import whisper
    logger.info("Loading Whisper model (%s)...", model_size)
    model = whisper.load_model(model_size)
    logger.info("Transcribing audio: %s", audio_path)
    result = model.transcribe(audio_path, fp16=False)
    return result


def download_and_transcribe(url, whisper_model='base'):
    import yt_dlp

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_template = os.path.join(tmpdir, 'audio.%(ext)s')

        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': audio_template,
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '128',
            }],
            'quiet': True,
            'no_warnings': True,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                title = info.get('title', 'Unknown')
                duration = info.get('duration', 0)
        except Exception as e:
            return None, None, None, f"Failed to download video: {str(e)}"

        # Locate the downloaded audio file
        audio_file = None
        for fname in os.listdir(tmpdir):
            if fname.startswith('audio') and (fname.endswith('.mp3') or fname.endswith('.m4a') or fname.endswith('.webm') or fname.endswith('.ogg')):
                audio_file = os.path.join(tmpdir, fname)
                break

        if not audio_file:
            return None, None, None, "Could not locate downloaded audio file."

        try:
            result = transcribe_audio_with_whisper(audio_file, whisper_model)
        except Exception as e:
            return None, None, None, f"Transcription failed: {str(e)}"

        segments = [
            {'start': round(seg['start'], 2), 'text': seg['text'].strip()}
            for seg in result.get('segments', [])
        ]
        return result['text'].strip(), segments, title, None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/transcript', methods=['POST'])
def get_transcript():
    data = request.get_json(silent=True) or {}
    url = (data.get('url') or '').strip()
    whisper_model = data.get('whisper_model', 'base')

    if not url:
        return jsonify({'error': 'No URL provided.'}), 400

    if whisper_model not in ('tiny', 'base', 'small', 'medium', 'large'):
        whisper_model = 'base'

    platform = detect_platform(url)
    logger.info("Processing URL: %s (platform: %s)", url, platform)

    # --- YouTube: try fast transcript API first ---
    video_id = extract_youtube_id(url)
    if video_id:
        transcript_data, error = get_youtube_transcript(video_id)
        if transcript_data:
            full_text = ' '.join(item['text'].strip() for item in transcript_data)
            segments = [
                {'start': round(item['start'], 2), 'text': item['text'].strip()}
                for item in transcript_data
            ]
            return jsonify({
                'platform': platform,
                'source': 'youtube_api',
                'source_label': 'YouTube Transcript API',
                'transcript': full_text,
                'segments': segments,
            })
        else:
            logger.warning("YouTube transcript API failed (%s), falling back to Whisper.", error)

    # --- All other platforms (or YouTube fallback): yt-dlp + Whisper ---
    full_text, segments, title, error = download_and_transcribe(url, whisper_model)
    if error:
        return jsonify({'error': error}), 500

    return jsonify({
        'platform': platform,
        'source': 'whisper',
        'source_label': f'Whisper ({whisper_model})',
        'title': title,
        'transcript': full_text,
        'segments': segments,
    })


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
