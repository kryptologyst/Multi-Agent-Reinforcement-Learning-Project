#!/usr/bin/env python3
"""
Setup script for multi-agent RL project.
"""

import subprocess
import sys
import os


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed:")
        print(f"  Error: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("Multi-Agent RL Project Setup")
    print("=" * 40)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("Error: Python 3.8+ is required")
        sys.exit(1)
    
    print(f"✓ Python {sys.version.split()[0]} detected")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("Warning: Some dependencies may not have installed correctly")
    
    # Run tests
    if not run_command("python -m pytest tests/ -v", "Running tests"):
        print("Warning: Some tests failed")
    
    # Create necessary directories
    directories = ["logs", "checkpoints", "notebooks"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    print("\nSetup completed!")
    print("\nNext steps:")
    print("1. Run demo: python demo.py")
    print("2. Train agents: python -m src.train --config config/default.yaml")
    print("3. Explore notebooks: jupyter notebook notebooks/")
    print("4. Run CLI: python -m src.cli --help")


if __name__ == "__main__":
    main()
