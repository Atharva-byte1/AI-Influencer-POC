# AI Influencer POC

An AI-powered proof of concept for generating talking-head videos using authorized influencer face and voice references.

The project combines voice cloning and facial animation to generate a video in which a digital representation of an authorized person speaks a custom script.

## Project Objective

To develop an end-to-end prototype that:

1. Extracts face images and audio from reference videos.
2. Analyzes and prepares reference voice samples.
3. Generates speech from a custom script using voice cloning.
4. Animates a reference face image using the generated speech.
5. Produces a talking-head video for evaluation.

## System Workflow

Reference Video → Audio & Frame Extraction → Voice Cloning → Generated Audio → Facial Animation → Final Video

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| IndicF5 | Voice cloning and speech generation |
| SadTalker | Talking-head video generation |
| OpenCV | Video and frame processing |
| FFmpeg | Audio and video processing |
| PyTorch | Deep learning framework |
| Google Colab | GPU-based execution |

## Project Structure

```text
AI-Influencer-POC/
│
├── analysis/
│   ├── transcribe_audio.py
│   └── video_analysis.py
│
├── notebooks/
│   └── influencer_poc.ipynb
│
├── .gitignore
└── README.md
```

## Main Components

### 1. Video Analysis
Extracts frames and audio from reference videos to prepare the input data for subsequent stages.

### 2. Voice Cloning – IndicF5
Uses an authorized reference voice sample to generate speech from a custom text script.

### 3. Talking-Head Generation – SadTalker
Takes a reference face image and generated audio to create an animated talking-head video with synchronized facial movements.

## Current Progress

- Reference video processing implemented.
- Audio and frame extraction tested.
- IndicF5 voice generation tested.
- SadTalker talking-head generation tested.
- End-to-end prototype workflow experimented with.

## Current Limitations

- Voice generation may produce pronunciation errors or omit words.
- Voice quality depends on reference audio clarity and transcript accuracy.
- SadTalker animates a still image and does not reproduce complete body movements or natural gestures.
- Video generation can be computationally expensive and may require GPU resources.
- Generated output requires manual quality evaluation.

## Future Improvements

- Improve voice similarity and pronunciation accuracy.
- Improve lip synchronization and facial expression consistency.
- Explore more natural body gestures.
- Optimize inference speed and output quality.
- Develop a more streamlined end-to-end workflow.

## Responsible Use

This project must only be used with explicit authorization from the person whose face and voice are being replicated.

Generated videos should be disclosed as AI-generated. Reference videos, audio samples, credentials, and other private assets should not be uploaded publicly.

## References

- [IndicF5 – AI4Bharat](https://github.com/ai4bharat/IndicF5)
- [SadTalker](https://github.com/OpenTalker/SadTalker)

## Disclaimer

This is an educational and interview proof-of-concept project. It is not affiliated with or endorsed by IndicF5 or SadTalker.
