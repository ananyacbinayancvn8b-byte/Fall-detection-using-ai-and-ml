Fall Detection Using AI and Machine Learning

Overview

This project is an AI-based Fall Detection System developed using Python and Machine Learning. It monitors a live camera feed to detect human falls in real time. When a fall is detected, the system automatically sends an email alert to the designated recipient, making it useful for elderly care and emergency monitoring.

Features

- Real-time fall detection using a webcam
- Human pose estimation with AI
- Automatic email alerts when a fall is detected
- Live monitoring through a simple web interface
- Fast and lightweight implementation

Technologies Used

- Python
- Flask
- OpenCV
- MediaPipe
- HTML
- CSS
- SMTP (Email Alerts)

Project Structure

camera/
├── app.py
└── templates/
    └── index.html

Installation

1. Clone the repository.
2. Install the required Python packages.
3. Configure the sender and recipient email details in the application.
4. Run the application:
   python app.py
5. Open the application in your browser and start monitoring.

How It Works

1. The webcam captures live video.
2. MediaPipe detects the person's body pose.
3. The system analyzes the posture to identify a fall.
4. If a fall is detected, an email alert is automatically sent to the configured recipient.
5. The monitoring interface continues to display the live video feed.

Future Enhancements

- SMS and WhatsApp alerts
- Mobile application integration
- Cloud-based monitoring
- Enhanced accuracy using deep learning models
- Support for multiple camera feeds



Author

Ananya C Binayan
