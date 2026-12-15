# AmroodCheck: Guava Ripeness Classifier

**A simple overview of how the project works, from photos to the iPhone app.**

---

## 1. What AmroodCheck Does
AmroodCheck looks at a photo of a guava and sorts it into one of three ripeness stages:

- **Unripe** — firm and green.
- **Semi-ripe** — starting to soften and turn yellow-green.
- **Ripe** — soft and yellow, ready to eat.

---

## 2. The Photos We Used
We built the entire project using **150 guava photos** collected for this project, split evenly across the three stages (50 photos per stage).

To make sure the models are tested fairly:
- Photos that look very similar to each other (such as different angles of the same fruit) are grouped together before splitting.
- Roughly two-thirds of the groups are used for **training** the models, and the remaining third is held out for **testing (validation)** so the model never sees the same guava in both sets.

---

## 3. Cleaning the Photos Before Prediction
Before any model sees a photo, a small preprocessing step cleans it up:
1. **Fix rotation** so sideways phone photos sit upright.
2. **Optional white balance** adjusts the colors using the white paper around the border to reduce warm or cool room-lighting tint.
3. **Resize to a square** with a white border.
4. **Remove the background** by keeping only the colored guava in the center and turning shaded paper corners or shadows into plain white.

![Sample cleaned guava inputs](outputs/figures/preprocessing.png)

---

## 4. Three Models Compared
We trained and compared three different approaches on the same cleaned photos:

- **SVM & Random Forest (Color Baselines):** Look at simple color measurements of the guava (how much red, green, yellow, and brightness the fruit has). Because unripe guavas are green and ripe guavas turn yellow, simple color rules already work very well on clean paper photos.
- **MobileNetV2 (Deep Learning):** A pretrained image network that looks at both color and surface texture (spots, shading, and shape). We kept its main visual layers frozen and only trained a small final decision layer so it does not memorize our small dataset.

### What Happened on Held-Out Photos
All three models performed strongly on the held-out validation photos:
- **MobileNetV2 (without white balance)** got every held-out photo right (**100%**).
- **SVM and Random Forest** got nearly every photo right (**98%** without white balance, **100%** with white balance).
- When a mistake happened, it was always between two neighboring stages (for example, *semi-ripe* vs *ripe*), where the color transition is gradual.

---

## 5. Seeing Why the Model Decided (Grad-CAM)
For MobileNetV2, we added **Grad-CAM** ("See why"). It places a colored heat map over the guava showing which parts of the fruit's skin influenced the prediction most. This helps us confirm the model is looking at the guava itself rather than the background.

*(SVM and Random Forest only use summary color numbers, so Grad-CAM is available for MobileNetV2 only.)*

![Grad-CAM example highlighting the guava](outputs/gradcam/AK-R1_01_gradcam.png)

---

## 6. Web Demo & Offline iPhone App
- **Streamlit Web App (`app.py`):** Lets you upload a guava photo on your Mac, switch between the three models, toggle white balance, and inspect the Grad-CAM overlay.
- **iPhone App (`AmroodCheck`):** Runs all three models (MobileNetV2 + Grad-CAM, SVM, and Random Forest) **directly on the iPhone** with no Mac or internet connection needed. It includes a guided walkthrough, camera/library picker, smooth guava-slicing animations, a Test Set Mode that locks the true stage before predicting, and a History tab that saves scans across app restarts.

---

## 7. Key Limitations
- **Controlled background:** All photos were taken on plain light paper; performance on cluttered backgrounds (like trees or market stalls) has not been tested yet.
- **Small dataset:** With 150 photos total, the models should be tested on new guavas from different lighting and varieties before real-world deployment.
- **Confidence scores:** The percentage shown next to a prediction is a raw model score, not a calibrated real-world probability.

---

## My contribution
*(To be filled in by you.)*
