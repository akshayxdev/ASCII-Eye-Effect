# ASCII Eye Tracking Effect 👁️

A Python-based ASCII Eye Tracking Effect that detects facial landmarks, tracks eye movement, and transforms the eye region into animated ASCII characters.

## ✨ Features

- Real-time face and eye landmark detection
- Eye-centred rotation
- Smooth eye tracking
- ASCII character rendering
- Adjustable brightness and contrast
- Slow-motion video playback
- Continuous video looping
- Stable tracking with temporary frame retention

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy

## 📁 Project Structure

```text
ASCII-Eye-Effect/
│
├── live_ascii.py
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/akshayxdev/ASCII-Eye-Effect.git
```

Navigate into the project:

```bash
cd ASCII-Eye-Effect
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🎬 Setup

1. Add your own video to the project folder.
2. Rename the video to `video.mp4`.
3. Make sure `VIDEO_PATH` in `live_ascii.py` is set to `video.mp4`.

## ▶️ Run the Project

```bash
python live_ascii.py
```

Press **Q** to exit the effect.

## ⚡ Customization

You can customize:

- ASCII character density
- Playback speed
- Eye crop dimensions
- Tracking smoothness
- Rotation smoothness

These settings are available at the beginning of `live_ascii.py`.

## 👨‍💻 Author

**Akshay Kashyap**

GitHub: https://github.com/akshayxdev

---

If you like this project, consider giving it a ⭐ on GitHub!
