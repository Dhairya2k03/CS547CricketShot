"""
Build the project report as a Word file (.docx).

Install once:   pip install python-docx
Run:            python make_report.py
Result:         Cricket_Shot_Classification_Report.docx  (in the same folder)

1. Edit YOUR_NAME, YOUR_CLASS and REPORT_DATE just below.
2. Run this script from the project folder, so it can find the chart images
   (confusion_matrix_r2plus1d.png, training_curves_r2plus1d.png, ...).
   Any image it cannot find is left as a visible [missing figure] note.
3. Open the .docx in Word / Pages / Google Docs and add the full author list
   and title for reference 1.
"""

import os
import re
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

# ---------------- EDIT THESE ----------------
YOUR_NAME = "Your Name"
YOUR_CLASS = "Class / School"
REPORT_DATE = "Date"
OUTPUT = "Cricket_Shot_Classification_Report.docx"
# --------------------------------------------

doc = Document()

# Page setup: US Letter, 1 inch margins
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))

# Base styles
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15

for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
    st = doc.styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.keep_with_next = True

# Page number in the footer
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), tag)
    else:
        el = OxmlElement("w:instrText")
        el.set(qn("xml:space"), "preserve")
        el.text = text
    run._r.append(el)


# ---------------- helpers ----------------
def add_runs(par, text, size=None, italic=False):
    """Write text into a paragraph; **double stars** make bold."""
    for i, chunk in enumerate(re.split(r"\*\*", text)):
        if not chunk:
            continue
        r = par.add_run(chunk)
        r.bold = (i % 2 == 1)
        r.italic = italic
        if size:
            r.font.size = Pt(size)


def P(text, italic=False, align=None):
    par = doc.add_paragraph()
    add_runs(par, text, italic=italic)
    if align:
        par.alignment = align
    return par


def H1(text):
    doc.add_heading(text, level=1)


def H2(text):
    doc.add_heading(text, level=2)


def bullets(items):
    for t in items:
        add_runs(doc.add_paragraph(style="List Bullet"), t)


def numbered(items):
    for t in items:
        add_runs(doc.add_paragraph(style="List Number"), t)


def code(text):
    for line in text.split("\n"):
        par = doc.add_paragraph()
        par.paragraph_format.space_after = Pt(0)
        par.paragraph_format.left_indent = Inches(0.3)
        r = par.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(10)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def table(headers, rows, widths):
    """widths = inches per column (should add up to about 6.5)."""
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        add_runs(c.paragraphs[0], "**" + h + "**", size=10)
        shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v), size=10)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(2)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(path, caption):
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(5.6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = P(caption, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    else:
        P("[Missing figure: " + path + " was not found. Run this script from the "
          "project folder, or insert the image here by hand.] " + caption, italic=True)
        print("WARNING: could not find", path)


# ---------------- title ----------------
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = title.add_run("Cricket Batting Shot Classification Using Deep Learning")
r.bold = True
r.font.size = Pt(24)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
P(f"By {YOUR_NAME} | {YOUR_CLASS} | {REPORT_DATE}")

# ---------------- abstract ----------------
H1("Abstract")
P("This project builds deep learning models that recognize which batting shot is being played in "
  "cricket, choosing among ten shot types: cover drive, defense, flick, hook, late cut, lofted drive, "
  "pull, square cut, straight drive, and sweep. Five models were trained and compared, from a simple "
  "single-image network up to a pretrained video network. A model that looks at one frame reached "
  "about 63% accuracy, models that combine image features with a recurrent network (GRU) over time "
  "reached 74% and 76% per video, and a fine-tuned R(2+1)D-18 video network reached 90% on 250 unseen "
  "test videos. The results show that cricket shots are identified mainly by motion rather than by a "
  "single pose, and that a video network pretrained on human actions captures that motion far better "
  "than frozen image features do.")

# ---------------- 1 introduction ----------------
H1("1. Introduction")
P("Batting is the most complex skill in cricket, and a single ball can be answered with many different "
  "shots. Recognizing automatically which shot was played is useful for coaching feedback, match "
  "analytics, and tagging highlights. It is also a hard computer vision problem: different shots share "
  "similar body positions at some moments, camera angles and lighting vary, and the difference between "
  "two shots often lies in how the body and bat move rather than in any one pose.")
P("This project uses deep neural networks to classify ten batting shots and asks three questions:")
numbered([
    "How accurately can a neural network identify a shot from one still image?",
    "Does looking at a sequence of frames improve accuracy?",
    "Does fine-tuning a video network that was pretrained on human actions improve accuracy further?",
])

# ---------------- 2 dataset ----------------
H1("2. Dataset")
P("The data comes from a public cricket shot video dataset hosted on Hugging Face, which is based on the "
  "CricShot10 dataset. It contains 1,750 short videos, each showing one batting shot, labeled with one "
  "of ten classes: cover, defense, flick, hook, late cut, lofted, pull, square cut, straight, and sweep.")
P("The dataset is already divided into training, validation, and test sets by video, with the same "
  "number of videos per class in each set:")
table(["Split", "Videos per class", "Total videos"],
      [["Training", "125", "1,250"], ["Validation", "25", "250"], ["Test", "25", "250"]],
      [2.2, 2.2, 2.1])
P("Because the split is by video, frames from one video never appear in two different sets. If frames "
  "from the same video were shared between training and testing, the model could memorize them and the "
  "test accuracy would look better than it really is. The dataset authors state that it was released "
  "for research purposes and that it does not cover every variation of each shot; lighting and camera "
  "angle can affect performance.")

# ---------------- 3 methods ----------------
H1("3. Methods")
H2("3.1 Data preparation")
P("Videos were decoded with OpenCV. Frames were sampled at evenly spaced positions across each video, "
  "resized, and normalized with the statistics expected by each pretrained network. The model with the "
  "best validation accuracy was kept for each experiment, and the test set was used only once at the "
  "end to report results.")
P("Two ideas are used repeatedly. **Transfer learning** means starting from a network already trained on "
  "a large dataset (ImageNet for images, Kinetics-400 for videos) so that it does not need to learn "
  "basic visual features from only 1,250 videos. A **GRU** (gated recurrent unit) is a type of recurrent "
  "neural network that reads a sequence of inputs in order, which lets a model use the order of frames "
  "and therefore the motion.")

H2("3.2 Model 1: Single-frame baseline (frozen MobileNetV2)")
P("A MobileNetV2 network pretrained on ImageNet was used as a fixed feature extractor, and only a new "
  "final classification layer was trained. The input was a single frame (8 frames per video, 224 x 224 "
  "pixels). Training used the Adam optimizer with a learning rate of 0.001 for 3 epochs, with small "
  "random rotations and brightness changes. This is the simplest approach and serves as the baseline.")

H2("3.3 Model 2: CNN + GRU, 16 frames")
P("Sixteen evenly spaced frames per video were passed through the frozen MobileNetV2, giving a "
  "1,280-number feature vector for each frame. A bidirectional GRU (hidden size 256) read the 16 vectors "
  "in order, the outputs were averaged over time, and a final layer predicted the shot. Dropout (0.3 on "
  "inputs, 0.5 before the output) and label smoothing (0.1) were used to reduce overfitting. The model "
  "was trained for 60 epochs with the AdamW optimizer and a cosine learning rate schedule.")

H2("3.4 Model 3: CNN + GRU, 32 frames with augmentation")
P("This model uses the same structure as Model 2 but with 32 frames per video and data augmentation. "
  "Each training video produced one clean clip and four augmented clips (random crop of 75 to 100 "
  "percent of the frame, rotation up to 8 degrees, brightness and contrast changes of 30 percent, and "
  "random mirroring), giving 6,250 training clips. The same change was applied to every frame of a clip "
  "so the motion was not distorted. Validation and test videos were never augmented. Training ran for "
  "40 epochs.")

H2("3.5 Model 4: Fine-tuned R(2+1)D-18 video network")
P("R(2+1)D-18 is a video network that splits 3D convolutions into a spatial part and a temporal part. "
  "It was pretrained on Kinetics-400, a large dataset of human action videos, so it already understands "
  "body movement. Unlike Models 1 to 3, all of its layers were fine-tuned on the cricket data. The input "
  "was 16 frames of 112 x 112 pixels, taken from 32 stored frames (every second frame, with a random "
  "starting offset during training). Training augmentation was random crop, random mirror, and "
  "brightness and contrast jitter. The final layer was replaced with dropout (0.5) and a 10-way linear "
  "layer. Training used AdamW (learning rate 0.0001 for the pretrained layers and 0.001 for the new "
  "layer), weight decay 0.01, label smoothing 0.1, gradient clipping, bfloat16 mixed precision, a batch "
  "size of 8, and 15 epochs. At test time each prediction averaged the clip and its mirror image.")

H2("3.6 Model 5: Fine-tuned ResNet-50 for single images")
P("To recognize a shot from one picture, a ResNet-50 pretrained on ImageNet was fine-tuned end to end on "
  "single frames (8 per video, 224 x 224 pixels) with random crops, mirroring, and brightness and "
  "contrast jitter. It was trained for 12 epochs with AdamW using the same learning-rate settings as "
  "Model 4.")

# ---------------- 4 setup ----------------
H1("4. Experimental Setup")
P("All code was written in Python with PyTorch and torchvision, with OpenCV for video decoding and "
  "scikit-learn for evaluation. Model 1 was trained on a MacBook Air using its built-in GPU. Models 2 to "
  "5 were trained on a desktop PC with an NVIDIA GeForce RTX 5060. A random seed of 42 was used "
  "throughout.")
P("Results are reported as accuracy, precision, recall, and F1 score for each shot, plus a confusion "
  "matrix, which shows which shots are mistaken for which. Models 2 to 4 make one prediction per video. "
  "Models 1 and 5 make one prediction per frame, with an extra video-level result for Model 5 obtained "
  "by averaging the predictions of a video's 8 frames.")

# ---------------- 5 results ----------------
H1("5. Results")
H2("5.1 Overall comparison")
table(["Model", "Input", "Test accuracy", "Test set unit"],
      [["1. MobileNetV2, frozen, single frame", "1 image", "36%", "2,000 frames"],
       ["5. ResNet-50, fine-tuned, single frame", "1 image",
        "63% (72% when averaging 8 frames of a video)", "2,000 frames"],
       ["2. CNN + GRU", "16 frames", "74%", "250 videos"],
       ["3. CNN + GRU with augmentation", "32 frames", "76%", "250 videos"],
       ["4. R(2+1)D-18, fine-tuned", "16 frames", "**90%**", "250 videos"]],
      [2.4, 0.9, 2.0, 1.2])
P("Model 4 classified 225 of the 250 test videos correctly. Frame-level and video-level results are not "
  "perfectly comparable, since they use different numbers of test items, but the trend is clear.")

H2("5.2 Results by shot for the best model (R(2+1)D-18)")
table(["Shot", "Precision", "Recall", "F1 score"],
      [["Cover", "0.96", "0.88", "0.92"], ["Defense", "0.96", "0.96", "0.96"],
       ["Flick", "1.00", "0.92", "0.96"], ["Hook", "0.85", "0.88", "0.86"],
       ["Late cut", "0.85", "0.88", "0.86"], ["Lofted", "0.89", "0.96", "0.92"],
       ["Pull", "0.83", "0.76", "0.79"], ["Square cut", "0.78", "0.84", "0.81"],
       ["Straight", "1.00", "0.96", "0.98"], ["Sweep", "0.92", "0.96", "0.94"],
       ["**Average**", "**0.90**", "**0.90**", "**0.90**"]],
      [2.0, 1.5, 1.5, 1.5])

H2("5.3 F1 score by shot across all models")
table(["Shot", "Model 1 (frame, frozen)", "Model 5 (frame, fine-tuned)", "Model 2 (GRU, 16f)",
       "Model 3 (GRU, 32f + aug)", "Model 4 (R(2+1)D)"],
      [["Cover", "0.28", "0.58", "0.71", "0.69", "0.92"],
       ["Defense", "0.82", "0.92", "0.96", "0.94", "0.96"],
       ["Flick", "0.29", "0.54", "0.61", "0.60", "0.96"],
       ["Hook", "0.22", "0.70", "0.81", "0.88", "0.86"],
       ["Late cut", "0.22", "0.68", "0.79", "0.78", "0.86"],
       ["Lofted", "0.47", "0.58", "0.72", "0.78", "0.92"],
       ["Pull", "0.30", "0.53", "0.62", "0.58", "0.79"],
       ["Square cut", "0.08", "0.32", "0.56", "0.62", "0.81"],
       ["Straight", "0.37", "0.70", "0.91", "0.91", "0.98"],
       ["Sweep", "0.45", "0.65", "0.75", "0.82", "0.94"]],
      [1.0, 1.1, 1.15, 1.05, 1.15, 1.05])

H2("5.4 Figures")
figure("confusion_matrix_r2plus1d.png",
       "Figure 1. Confusion matrix of the best model (R(2+1)D-18) on the 250 test videos.")
figure("training_curves_r2plus1d.png",
       "Figure 2. Accuracy and loss during training of the best model.")
figure("confusion_matrix_image.png",
       "Figure 3. Confusion matrix of the single-image ResNet-50 model on the 2,000 test frames.")
figure("confusion_matrix_gru.png",
       "Figure 4. Confusion matrix of the CNN + GRU model with 16 frames.")

H2("5.5 Example predictions")
P("The trained models were tried on a pull shot from the test set (a video the models never saw in "
  "training). The single-image model, given one frame from the middle of the video, predicted cover "
  "with 48% confidence, and pull was not in its top three. The video model, given the whole clip, "
  "predicted pull with 86.6% confidence. On two other pull videos, the video model predicted pull "
  "(74.9%) for one and late cut (36.9%) for the other. The wrong prediction came with low confidence and "
  "close runners-up, whereas its correct predictions had much higher confidence.")

# ---------------- 6 discussion ----------------
H1("6. Discussion")
P("**Motion is the key information.** The best single-image model reached 63%, while the video model "
  "reached 90%. Averaging the predictions of 8 frames from the same video raised the single-image model "
  "from 63% to 72%, which also shows that seeing more of the shot helps. The pull example in Section 5.5 "
  "shows this directly: the same shot is misclassified from one frame and correctly classified from "
  "the video.")
P("**Fine-tuning a video network helped most.** Models 2 and 3 used frozen image features and a GRU. They "
  "improved a lot over the single-frame baseline (36% to 74%), but they overfit: training accuracy "
  "reached nearly 100% while validation accuracy stayed around 70 to 78%. Augmentation (Model 3) added "
  "only about two points, which is within the uncertainty of a 250-video test set. In contrast, "
  "R(2+1)D-18 had been pretrained on human action videos and was fine-tuned on all layers, so it learned "
  "cricket-specific motion patterns, and its test accuracy was 14 points higher than Model 3.")
P("**Some shots are harder than others.** Defense and straight drive are the easiest shots in every model, "
  "probably because they have distinctive body positions and short, simple motions. Pull and square cut "
  "are the hardest in all models. These shots involve a similar horizontal bat swing and a similar body "
  "turn, and they differ mainly in height and direction, which is subtle in low-resolution video.")
P("**Confidence is informative.** The model's wrong answers tended to have low confidence, which suggests "
  "that a confidence threshold could be used to flag uncertain predictions in a real application.")

# ---------------- 7 limitations ----------------
H1("7. Limitations")
bullets([
    "The test set has only 250 videos (25 per shot), so accuracy figures have an uncertainty of roughly 4 "
    "to 5 percentage points, and per-shot scores are noisy because one video changes a shot's recall by "
    "4 points.",
    "Validation accuracy was used to pick the best training epoch, which makes validation numbers slightly "
    "optimistic. Test numbers were measured once.",
    "It is not known whether the training and test videos come from the same source footage or the same "
    "players. If they do, accuracy on completely new footage could be lower.",
    "The models were only informally tried on pictures and videos from outside the dataset. Different "
    "camera angles, lighting, and image quality are likely to reduce accuracy.",
    "Random mirroring was used as augmentation, on the assumption that a mirrored right-handed batter "
    "looks like a left-handed one. This was not tested separately.",
    "Single-image prediction cannot be as accurate as video prediction because one frame contains no "
    "motion.",
    "Frame and video results are measured on different test units, so they are not perfectly like-for-like.",
])

# ---------------- 8 future work ----------------
H1("8. Future Work")
bullets([
    "Evaluate on a larger and more varied set of videos, including footage from other cameras and players.",
    "Add pose estimation (for example body keypoints) as an additional input or as a separate model for "
    "comparison.",
    "Use higher-resolution frames and longer clips.",
    "Average several trained models (an ensemble) for a small accuracy gain.",
    "Add visual explanations such as Grad-CAM to show which parts of the video the model uses.",
    "Build a simple application that accepts a video and displays the predicted shot with its confidence.",
])

# ---------------- 9 conclusion ----------------
H1("9. Conclusion")
P("This project showed that a neural network can classify cricket batting shots well when it sees the "
  "motion. A fine-tuned R(2+1)D-18 video network reached 90% accuracy on 250 unseen test videos, "
  "compared with 36% for a frozen single-frame baseline, 63% for a fine-tuned single-image model, and 74 "
  "to 76% for CNN + GRU models. The main finding is that motion carries most of the information in a "
  "batting shot, and that a video network pretrained on human actions and fine-tuned end to end is the "
  "most effective of the approaches tried. The main remaining weaknesses are the pull and square cut "
  "shots, a small test set, and untested performance on footage from outside the dataset.")

# ---------------- references ----------------
H1("References")
numbered([
    "CricShot10 dataset and its original publication, Sensors, 2021, 21(8), 2846 "
    "(https://doi.org/10.3390/s21082846). [Add the full author list and title from the paper's web page.]",
    "Cricket shot video dataset (cricket-shot), Hugging Face, based on CricShot10.",
    "Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L.-C. (2018). MobileNetV2: Inverted "
    "Residuals and Linear Bottlenecks. CVPR.",
    "He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.",
    "Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., and Paluri, M. (2018). A Closer Look at "
    "Spatiotemporal Convolutions for Action Recognition. CVPR.",
    "Cho, K., et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical "
    "Machine Translation. EMNLP.",
    "Kay, W., et al. (2017). The Kinetics Human Action Video Dataset. arXiv:1705.06950.",
    "Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. "
    "NeurIPS.",
])

# ---------------- appendix ----------------
H1("Appendix A. Demo and usage")
P("The trained models are used through a command-line script, predict.py, which accepts a picture or a "
  "video and prints the three most likely shots with percentages.")
P("**How it chooses a model**")
bullets([
    "**Video file** (.mp4, .avi, .mov, .mkv): uses the fine-tuned R(2+1)D-18 model, which looks at 16 "
    "frames in order and averages its prediction with the mirrored clip. This is the 90% model.",
    "**Picture file** (.jpg, .png, and similar): uses the fine-tuned ResNet-50 model, which sees one frame "
    "and no motion. This is the 63% single-image model.",
])
P("**Commands**")
code("python predict.py pull_demo.mp4\npython predict.py my_pull_shot.jpg")
P("The demo video, pull_demo.mp4, is a pull shot from the test set (pull_0001) converted to mp4 with the "
  "helper script make_demo_video.py. Converting re-compresses the video, so its percentages may differ "
  "slightly from the original file.")
P("**Demo: the same pull shot as a picture and as a video**")
table(["Input", "Model used", "Prediction", "Correct?"],
      [["One frame from the middle of pull_0001", "ResNet-50 (picture)", "Cover, 48.2%", "No"],
       ["Whole clip pull_0001", "R(2+1)D-18 (video)", "Pull, 86.6%", "Yes"],
       ["Whole clip pull_0002", "R(2+1)D-18 (video)", "Pull, 74.9%", "Yes"],
       ["Whole clip pull_0003", "R(2+1)D-18 (video)", "Late cut, 36.9%", "No"]],
      [2.6, 1.7, 1.3, 0.9])
P("The same shot is misclassified from a single picture and classified correctly from the video, which "
  "shows directly that motion carries the information. The model's one wrong video prediction came with "
  "low confidence and close runners-up, whereas its correct predictions had much higher confidence. "
  "Three videos is a very small sample, so the accuracy figures in Section 5 remain the reliable measure "
  "of performance.")

doc.save(OUTPUT)
print("Saved", OUTPUT)