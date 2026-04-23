# tests/conftest.py
# Ensures the project root is on sys.path for all tests
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
