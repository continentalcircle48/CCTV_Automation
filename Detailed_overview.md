
---
## The Problem Statement

The core problem statement for this project was to take raw, unedited CCTV-style video and build a system that detects people and classifies their state into 'Active' or 'Idle'. 

But doing this on CCTV footage is completely different from normal video analysis. In typical AI datasets, a person takes up the whole screen. In CCTV footage, cameras are mounted high on walls. People appear as tiny, blurry figures far off in the distance. They get occluded behind objects, the lighting is poor, and the angles are extreme. 

We needed a solution that was robust enough to track these tiny figures reliably and figure out if they were moving enough to be considered 'Active' without relying on high-resolution facial or limb details.

---

## The Pipeline Overview
**Visuals:** A flowchart: Video -> Frame Extraction -> Detection (YOLO) -> Tracking (ByteTrack) -> Signal Extraction -> Final Classification.



First, we take the raw video file and break it down into individual images, or frames. For a standard video, this happens 30 times a second. 

For every single frame, we run our **Detection** algorithm to draw a bounding box around any person it sees. 
Next, we pass those boxes to our **Tracking** algorithm. The tracker's job is to give each person a unique ID and follow them from frame to frame. 
Once we have a tracked person, we build a 30-frame 'history' of their movement. We perform **Signal Extraction** on this history to calculate the math behind their movement. 
Finally, we pass those mathematical signals into our **Classifier** to make the ultimate decision: is Person ID #1 Active or Idle?"

---

## Deep Dive: Detection & Tracking
**Visuals:** An image of YOLO bounding boxes, and an illustration of ByteTrack predicting a trajectory box overlapping with a YOLO box (IoU).

For detection, I used the **YOLO** architecture, which stands for 'You Only Look Once'. YOLO is a state-of-the-art neural network that looks at the entire frame in a single pass. It instantly outputs bounding boxes and confidence scores for every person it finds. It's incredibly fast, which is crucial for video processing.

But YOLO has a major limitation: it has no memory. If it sees a person in Frame 1 and Frame 2, it doesn't know they are the same person. 

To give our system memory, I used a tracking algorithm called **ByteTrack**. ByteTrack works by predicting the future. If a person is walking right at 5 pixels per frame, ByteTrack predicts their bounding box in the next frame will be 5 pixels to the right. When YOLO provides the new detections for that next frame, ByteTrack calculates the overlap between its prediction and YOLO's actual detection. This mathematical overlap is called **Intersection over Union, or IoU**. If the overlap is high, ByteTrack links them together and keeps the same ID. This allows us to track an individual over time."

---

## The Math Behind Activity (The Three Signals)
**Visuals:** Three icons or brief formulas representing Displacement ($S_{disp}$), Aspect Ratio Variance ($S_{asp}$), and Frame Difference ($S_{diff}$).

Once we are tracking a person, how do we know if they are active? Instead of using a complex, heavy AI to guess their action, I used pure statistics. I extract three specific signals over a 30-frame window.

**Signal 1 is Displacement.** We calculate the Euclidean distance their center point moves from frame to frame, and add it all up. To account for camera depth, we divide this by the diagonal size of their bounding box. If this number is high, the person is walking or running.

**Signal 2 is Aspect Ratio Variance.** We look at the width divided by the height of their bounding box and calculate the statistical variance over time. If a person bends down to pick something up, their box changes from a tall rectangle to a wide square. A high variance here catches crouching and reaching.

**Signal 3 is Frame Difference.** We crop the image exactly to the person's bounding box, and compare the raw pixels of that crop between consecutive frames. We calculate the mean absolute difference. This is brilliant because it catches in-place manual labor. If someone is standing perfectly still but hammering a nail or typing, their displacement is zero, but their pixel difference is very high.

---

## Fusing the Signals (EMA)
**Visuals:** The fusion equation: $Score = (w_{disp}S_{disp} + w_{asp}S_{asp} + w_{diff}S_{diff}) \cdot \text{Confidence}$ and the EMA equation.

With our three signals calculated, we fuse them together using a weighted formula. We assign a weight to Displacement, Aspect Variance, and Frame Difference. We also multiply this score by YOLO's detection confidence. This is a safety measure—if YOLO is only 20% sure it sees a person through the fog, we heavily discount their movement score so we don't get false alarms from blurry pixels.

Human movement is jittery. To prevent our system from flashing between 'Active' and 'Idle' every fraction of a second, we apply an **Exponential Moving Average, or EMA**. 
The EMA formula takes our raw score for the current frame, multiplies it by a smoothing factor (alpha), and adds it to the smoothed score from the previous frame. This acts like a shock absorber. The final smoothed score must cross a specific 'Active Threshold' for the person to be labeled as Active.

---

## Experimental Setup
**Visuals:** A table showing the 9 models (v8, 11, 26 across n, s, m) and the 4 configurations.

To find the perfect combination of AI and statistics, I set up a massive automated experiment. 

I tested 9 different models: YOLO version 8, version 11, and version 26. For each version, I tested the Nano, Small, and Medium sizes.

I ran each of those 9 models through 4 different statistical configurations.
1. **`balanced_th0.15`**: Gave equal 25% weights to in-place work and 50% to walking, with a low 0.15 threshold.
2. **`displacement_heavy`**: Gave 70% weight to walking, mostly ignoring in-place work.
3. **`in_place_heavy`**: Gave 60% weight to pixel frame-differences, prioritizing stationary manual labor.
4. **`balanced_th0.30`**: The same as balanced, but with a highly strict 0.30 threshold.

---

## Configuration Results
**Visuals:** High-level summary of configuration performance. Big red X over the `th0.30` config.

The results from the configurations were highly revealing. 

First, the strict threshold of `0.30` completely failed. Across all 9 models, requiring a score of 0.30 meant that almost all minute, fine-grained human movements were classified as 'Idle'. We proved that a threshold of `0.15` is the correct baseline for this math.

Second, we found that configuring the weights drastically changes the system's focus. The `displacement_heavy` config was great for tracking people crossing a campus. But for monitoring workers standing at an assembly line, the `in_place_heavy` configuration was a massive success. Shifting the weight to the Frame Difference signal allowed even our older models to suddenly detect tiny hand movements.

---

## Model Results - The "Gathering Time" Problem
**Visuals:** Comparison of a Nano model losing a track vs a Medium model keeping a track.

When analyzing the YOLO models, the most important finding was the impact of model size on what I call 'Gathering Time'. 

Our math requires 30 frames of continuous history to make a decision. The Nano models are incredibly fast, but they have shallow neural networks. They struggle to detect distant, blurry people. Because YOLO drops the detection, ByteTrack loses the ID. When the person is found again, they get a new ID, and the 30-frame gathering phase resets to zero. As a result, the Nano models spent most of the video just 'gathering' data and failing to classify.

The Medium models solved this completely. They have deeper feature maps that can resolve distant subjects. They lock onto a person instantly and never let go. Because the track doesn't drop, the 30-frame history builds up immediately, resulting in near-instant classifications.

---

## Conclusion & The Final Prototype
**Visuals:** A summary box highlighting `yolo11m` and `yolo26m` + `in_place_heavy_th0.15`.

In conclusion, the experiment proved that for CCTV footage, model *size* is more critical than model *generation* because of the distance factor. 

The ultimate winning combinations were the **YOLO11 Medium** and **YOLO26 Medium** models, paired with the **`in_place_heavy_th0.15`** configuration. This setup gave us the best of all worlds: the AI detected distant subjects perfectly so the tracker never lost them, and our multi-signal math successfully filtered out the noise to accurately flag minute manual labor. 

This project demonstrates that by combining state-of-the-art deep learning for detection with robust statistical formulas for behavior, we can successfully automate activity monitoring in complex, real-world CCTV environments. 

