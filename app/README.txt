Press a key, and AI Image Detector marks the pictures on your screen with how likely each one is to be AI-generated.
It runs on your own computer, and nothing is uploaded.

KEYS
  Ctrl+Shift+D (on a Mac: Cmd+Shift+D)  scan the screen once; press it again to remove the boxes
  The boxes also go away when something moves. On a playing video or a game they stay for 5 seconds.
  Red: probably AI. Green: probably real. Grey: not sure.

WINDOWS
  Unzip ai-image-detector-windows.zip, then double-click ai-image-detector.exe. Keep model.onnx next to it.
  If Windows says it protected your PC: More info > Run anyway. The app is not signed.
  Games must run in borderless or windowed mode.

MAC (Apple silicon and Intel)
  Unzip ai-image-detector-macos.zip and move the app to Applications. The app is not signed by Apple, so the first
  start is blocked: open System Settings > Privacy & Security, scroll down and choose Open Anyway.
  Allow Screen Recording when asked, then start the app again.

LINUX
  Unzip ai-image-detector-linux.zip and run ./ai-image-detector. It needs X11, or Wayland with XWayland.
  The key only works on X11; on Wayland use the button.

It can be wrong, most often with brand-new generators and small or heavily edited pictures. Do not use it as proof.
For non-commercial use only, because of its training data. The network starts from Meta's DINOv3, see DINOv3-LICENSE.md.
