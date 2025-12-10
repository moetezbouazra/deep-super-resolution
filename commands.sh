#!/bin/bash
# Run this script to see all available commands and options

cat << 'EOF'

╔══════════════════════════════════════════════════════════════════════╗
║              SUPER-RESOLUTION WEB APP - COMMAND GUIDE                ║
╚══════════════════════════════════════════════════════════════════════╝

🚀 LAUNCH COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Quick Launch (Recommended):
  $ cd app && ./launch.sh

Manual Launch:
  $ source venv/bin/activate
  $ python app/app.py

From Project Root:
  $ source venv/bin/activate && python app/app.py


📥 MODEL DOWNLOAD COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

List Available Models:
  $ python download_pretrained.py --list

Download Specific Model:
  $ python download_pretrained.py --model esrgan_x4
  $ python download_pretrained.py --model swinir_lightweight_x4
  $ python download_pretrained.py --model esrgan_x2

Download All Models:
  $ python download_pretrained.py --all


🔧 SETUP & INSTALLATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Create Virtual Environment:
  $ python3 -m venv venv
  $ source venv/bin/activate

Install Core Dependencies:
  $ pip install -r requirements.txt

Install Web App Dependencies:
  $ pip install -r app/requirements_app.txt

Install Everything:
  $ pip install -r requirements.txt -r app/requirements_app.txt


🧪 TESTING COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Test Quick Upscale (CLI):
  $ python quick_upscale.py test_input.jpg output.jpg

Generate Sample Images:
  $ python app/generate_samples.py

Test Model Loading:
  $ python test_inference.py


📊 INFORMATION COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Check Python Version:
  $ python --version

List Installed Packages:
  $ pip list

Check Gradio Installation:
  $ pip show gradio

Check PyTorch Installation:
  $ python -c "import torch; print(f'PyTorch {torch.__version__}')"

Check Available Models:
  $ ls -lh checkpoints/pretrained/


🐛 TROUBLESHOOTING COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Kill Process on Port 7860:
  $ lsof -ti:7860 | xargs kill -9

Reinstall Web Dependencies:
  $ pip install --upgrade -r app/requirements_app.txt

Clear Python Cache:
  $ find . -type d -name __pycache__ -exec rm -r {} +
  $ find . -type f -name "*.pyc" -delete

Check Port Usage:
  $ lsof -i :7860
  $ netstat -an | grep 7860


🌐 DEPLOYMENT COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Launch with Public URL (Gradio Share):
  1. Edit app.py line 485: demo.launch(share=True)
  2. Run: python app/app.py
  3. Get public URL: https://xxxxx.gradio.live

Launch for Network Access:
  1. Edit app.py line 484: server_name="0.0.0.0"
  2. Run: python app/app.py
  3. Access: http://<your-ip>:7860


📚 DOCUMENTATION FILES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Read Documentation:
  $ cat WEB_APP_COMPLETE.md       # Complete overview
  $ cat LAUNCH_APP.md              # Launch instructions
  $ cat app/README.md              # Full app documentation
  $ cat app/QUICKSTART.md          # Quick start guide


🎯 COMMON WORKFLOWS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

First Time Setup:
  1. source venv/bin/activate
  2. python download_pretrained.py --all
  3. cd app && ./launch.sh

Daily Use:
  1. cd app
  2. ./launch.sh
  3. Open http://127.0.0.1:7860

For Presentation:
  1. Prepare sample images
  2. cd app && ./launch.sh
  3. Open browser
  4. Use "Compare All" mode


📁 PROJECT STRUCTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Navigate to Folders:
  $ cd app/                        # Web application
  $ cd models/                     # Model architectures
  $ cd checkpoints/pretrained/     # Downloaded models
  $ cd app/assets/samples/         # Sample images

List Files:
  $ ls -la app/
  $ tree app/  (if tree is installed)


🔍 USEFUL CHECKS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Verify Virtual Environment:
  $ which python
  # Should show: .../venv/bin/python

Check Model Files:
  $ du -h checkpoints/pretrained/
  # ESRGAN_x4.pth: ~64 MB
  # SwinIR_lightweight_x4.pth: ~16 MB

Check App Files:
  $ wc -l app/app.py               # ~490 lines
  $ wc -l app/utils/*.py           # ~400+ lines total

System Info:
  $ uname -a                       # OS info
  $ df -h                          # Disk space
  $ free -h                        # Memory


💡 TIPS & TRICKS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Background Launch:
  $ nohup python app/app.py > app.log 2>&1 &
  $ tail -f app.log                # Monitor logs

Quick Test:
  $ cd app && python -c "import gradio as gr; print(gr.__version__)"

Environment Info:
  $ python -m pip check            # Check for issues
  $ pip list --outdated            # Check for updates


📞 GET HELP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

View This Help:
  $ ./commands.sh
  $ cat commands.sh

Read Documentation:
  $ less WEB_APP_COMPLETE.md
  $ less app/README.md

Check Logs:
  $ python app/app.py 2>&1 | tee app.log


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✨ QUICK START:
   cd app && ./launch.sh

🌐 ACCESS:
   http://127.0.0.1:7860

📖 DOCS:
   WEB_APP_COMPLETE.md

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

EOF
