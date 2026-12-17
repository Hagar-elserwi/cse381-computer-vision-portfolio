"""
Project 11: Build-Your-Own ISP - the interactive web page.

HOW TO RUN
  streamlit run app.py

The page shows the picture after every ISP stage. Sliders change the white
balance, the gamma and the sensor noise. Without an upload, it uses the first
photo in dataset/.
"""

import glob
import os

import cv2
import numpy as np
import streamlit as st

from isp_utils import psnr, run_pipeline, simulate_raw

st.title("Build-Your-Own ISP")
st.write("See how a camera turns raw sensor numbers into a photo, one stage at a time.")

# --- STEP 1: choose a photo (upload, or the first photo in dataset/) ---
upload = st.file_uploader("Upload a photo (a RAW mosaic is simulated from it)", type=["jpg", "jpeg", "png"])
scene = None
if upload:
    scene = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
    if scene is None:
        st.error("That file is not a readable image.")
        st.stop()
else:
    here = os.path.dirname(os.path.abspath(__file__))
    paths = sorted(p for kind in ("*.jpg", "*.jpeg", "*.png", "*.webp")
                   for p in glob.glob(os.path.join(here, "dataset", kind)))
    if paths:
        scene = cv2.imread(paths[0])
if scene is None:
    st.info("Upload a photo, or put one in the 'dataset' folder.")
    st.stop()

# --- STEP 2: controls ---
wb = st.slider("White balance strength", 0.0, 1.0, 1.0)
gamma = st.slider("Gamma", 1.0, 3.0, 2.2)
noise = st.slider("Sensor noise", 0.0, 20.0, 2.0)

# --- STEP 3: run the pipeline and let the visitor step through it ---
stages = run_pipeline(simulate_raw(scene, noise), wb, gamma)
names = [name for name, _ in stages]
chosen = st.select_slider("Pipeline stage", options=names, value=names[-1])
st.image(cv2.cvtColor(dict(stages)[chosen], cv2.COLOR_BGR2RGB), caption=chosen)

# --- STEP 4: compare the result with the original ---
final = stages[-1][1]
original = scene[: final.shape[0], : final.shape[1]]
left, right = st.columns(2)
left.image(cv2.cvtColor(final, cv2.COLOR_BGR2RGB), caption="Our ISP")
right.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), caption="Original")
st.metric("PSNR", f"{psnr(final, original):.2f} dB")
