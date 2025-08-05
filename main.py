
import subprocess
import sys
import os

# Change to the correct directory and run the application
if __name__ == "__main__":
    app_dir = "AI-Email-Assistant-with-LangChain-Gmail-API"
    app_file = "main.py"
    
    # Change to the application directory
    os.chdir(app_dir)
    
    # Run the Streamlit application
    subprocess.run([sys.executable, "-m", "streamlit", "run", app_file, "--server.address", "0.0.0.0", "--server.port", "5000", "--server.headless", "true"])
