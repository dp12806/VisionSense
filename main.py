"""
VisionSense - Main Entry Point
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from visionsense.app import VisionSenseApp


def main():
    """Launch the VisionSense application."""
    app = VisionSenseApp(sys.argv)
    sys.exit(app.run())


if __name__ == "__main__":
    main()

