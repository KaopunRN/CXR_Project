#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from PIL import Image
import os

BASE_DIR = os.path.dirname(__file__)

def load_icon(name, size=(20,20)):
    path = os.path.join(BASE_DIR, "icons", name)
    icon = Image.open(path).convert("RGBA")
    return icon.resize(size)


DEFAULT_CLASSES = ["covid", "normal", "pneumonia"]

DISPLAY = {
    "covid": "COVID-19",
    "normal": "Normal",
    "pneumonia": "Pneumonia"
}

CM_DISPLAY = {
    "covid": "COVID",
    "normal": "Normal",
    "pneumonia": "Pneumonia"
}

CLASS_COLORS = {
    "covid": (180, 60, 60),  
    "normal": (60, 140, 90),
    "pneumonia": (200, 140, 60)
}


class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        path = self.samples[index][0]
        return img, label, path


def safe_name(text: str) -> str:
    return text.lower().replace(" ", "_").replace("-", "_")


def find_first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return p
    return None


def get_report_fonts():
    bold_candidates = [
        "/mnt/c/Windows/Fonts/arialbd.ttf",
        "/mnt/c/Windows/Fonts/Arialbd.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/Arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/arialbd.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]

    regular_candidates = [
        "/mnt/c/Windows/Fonts/arial.ttf",
        "/mnt/c/Windows/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/arial.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    bold_path = find_first_existing(bold_candidates)
    regular_path = find_first_existing(regular_candidates)

    if bold_path and regular_path:
        title_font = ImageFont.truetype(bold_path, 36)
        section_font = ImageFont.truetype(bold_path, 20)
        text_font = ImageFont.truetype(regular_path, 18)
        info_font = ImageFont.truetype(regular_path, 15)
        return title_font, section_font, text_font, info_font

    return (
        ImageFont.load_default(),
        ImageFont.load_default(),
        ImageFont.load_default(),
        ImageFont.load_default()
    )

def normalize01(x, eps=1e-8):
    x = x.astype(np.float32)
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn + eps)


def build_model(name, num_classes):
    name = name.lower()

    if name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model

    if name in {"efficientnet_b0", "effb0"}:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    if name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model: {name}")


def pick_target_layer(model, model_name):
    model_name = model_name.lower()

    if model_name.startswith("resnet"):
        return model.layer4[-1]

    if "efficientnet" in model_name or model_name == "effb0":
        return model.features[-1]

    if "mobilenet" in model_name:
        return model.features[-1]

    raise ValueError(f"Cannot determine Grad-CAM target layer for model: {model_name}")


def load_model(ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device)
    config = state.get("config", {})

    model_name = state.get("model_name", config.get("model", "resnet50"))
    class_names = state.get("class_names", state.get("classes", DEFAULT_CLASSES))
    state_dict = state.get("model_state_dict", state.get("state_dict", None))
    img_size = int(state.get("img_size", config.get("img_size", 224)))

    if state_dict is None:
        raise KeyError("Checkpoint missing both 'model_state_dict' and 'state_dict'")

    cleaned_state = {}
    for k, v in state_dict.items():
        cleaned_state[k[7:] if k.startswith("module.") else k] = v

    model = build_model(model_name, len(class_names))
    model.load_state_dict(cleaned_state, strict=True)
    model.to(device)
    model.eval()

    return model, model_name, class_names, img_size


class GradCAM:
    def __init__(self, model, target):
        self.model = model
        self.grad = None
        self.act = None

        target.register_forward_hook(self.forward)
        target.register_full_backward_hook(self.backward)

    def forward(self, module, input, output):
        self.act = output

    def backward(self, module, grad_input, grad_output):
        self.grad = grad_output[0]

    def generate(self, x, cls):
        out = self.model(x)

        self.model.zero_grad(set_to_none=True)
        loss = out[:, cls].sum()
        loss.backward()

        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = (w * self.act).sum(dim=1)
        cam = F.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()
        cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]))
        cam = normalize01(cam)
        return cam


def pick_lung_components(binary_mask):
    h, w = binary_mask.shape
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )

    if num <= 1:
        return np.zeros((h, w), np.float32)

    candidates = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[i]

        if area < 0.01 * h * w:
            continue
        if bh < 0.18 * h or bw < 0.08 * w:
            continue
        if cy < 0.12 * h or cy > 0.88 * h:
            continue

        side_score = abs((cx / w) - 0.5)
        aspect_score = bh / max(bw, 1)
        score = area * (1.0 + 0.7 * side_score + 0.25 * aspect_score)
        candidates.append((i, score, cx))

    if not candidates:
        return np.zeros((h, w), np.float32)

    left = [c for c in candidates if c[2] < w * 0.5]
    right = [c for c in candidates if c[2] >= w * 0.5]

    chosen = []
    if left:
        chosen.append(sorted(left, key=lambda t: t[1], reverse=True)[0][0])
    if right:
        chosen.append(sorted(right, key=lambda t: t[1], reverse=True)[0][0])

    if not chosen:
        chosen = [sorted(candidates, key=lambda t: t[1], reverse=True)[0][0]]

    out = np.zeros((h, w), np.uint8)
    for idx in chosen:
        out[labels == idx] = 1
    return out.astype(np.float32)


def estimate_soft_lung_mask(gray_u8):
    h, w = gray_u8.shape

    img = cv2.GaussianBlur(gray_u8, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(img)

    inv = 255 - eq
    _, th = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    roi = np.zeros_like(th)
    x1, x2 = int(0.08 * w), int(0.92 * w)
    y1, y2 = int(0.10 * h), int(0.92 * h)
    roi[y1:y2, x1:x2] = 255
    th = cv2.bitwise_and(th, roi)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= max(w - 1, 1)
    yy /= max(h - 1, 1)

    top_suppress = np.clip((yy - 0.10) / 0.12, 0, 1)
    bottom_suppress = np.clip((0.94 - yy) / 0.12, 0, 1)

    left_corner = np.sqrt(((xx - 0.00) / 0.22) ** 2 + ((yy - 0.00) / 0.20) ** 2)
    right_corner = np.sqrt(((xx - 1.00) / 0.22) ** 2 + ((yy - 0.00) / 0.20) ** 2)
    corner_keep = np.minimum(np.clip(left_corner, 0, 1), np.clip(right_corner, 0, 1))

    prior = top_suppress * bottom_suppress * corner_keep
    prior = (prior > 0.25).astype(np.uint8) * 255
    th = cv2.bitwise_and(th, prior)

    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k2)

    lungs = pick_lung_components(th > 0)

    if lungs.max() <= 0:
        mask = np.zeros((h, w), np.float32)
        mask[int(0.12 * h):int(0.90 * h), int(0.10 * w):int(0.90 * w)] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=17, sigmaY=17)
        return normalize01(mask)

    lungs = cv2.dilate(
        lungs.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
        iterations=1
    ).astype(np.float32)

    lungs = cv2.GaussianBlur(lungs, (0, 0), sigmaX=15, sigmaY=15)
    return normalize01(lungs)


def make_anatomical_penalty(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= max(w - 1, 1)
    yy /= max(h - 1, 1)

    center_x = np.exp(-((xx - 0.5) ** 2) / (2 * (0.09 ** 2)))
    vertical_gate = np.exp(-((yy - 0.45) ** 2) / (2 * (0.20 ** 2)))
    mediastinum = center_x * vertical_gate

    tl = np.exp(-(((xx - 0.03) ** 2) / (2 * 0.10 ** 2) + ((yy - 0.03) ** 2) / (2 * 0.10 ** 2)))
    tr = np.exp(-(((xx - 0.97) ** 2) / (2 * 0.10 ** 2) + ((yy - 0.03) ** 2) / (2 * 0.10 ** 2)))
    shoulders = np.maximum(tl, tr)

    diaphragm = np.clip((yy - 0.84) / 0.10, 0, 1)

    penalty = 0.70 * mediastinum + 0.60 * shoulders + 0.45 * diaphragm
    penalty = np.clip(penalty, 0, 0.88)

    keep = 1.0 - penalty
    return np.clip(keep, 0.12, 1.0).astype(np.float32)


def largest_components(mask, k=2):
    mask_u8 = (mask > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return mask_u8.astype(np.float32)

    comps = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        comps.append((i, area))

    comps = sorted(comps, key=lambda t: t[1], reverse=True)[:k]
    out = np.zeros_like(mask_u8)
    for i, _ in comps:
        out[labels == i] = 1
    return out.astype(np.float32)


def focus_cam_for_display(cam, img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    cam = normalize01(cam)
    lung_soft = estimate_soft_lung_mask(gray)
    keep = make_anatomical_penalty(h, w)

    cam2 = cam * (0.20 + 0.80 * lung_soft) * keep

    thr = max(0.35, float(np.percentile(cam2, 70)))
    cam_bin = (cam2 >= thr).astype(np.float32)
    cam_bin = largest_components(cam_bin, k=2)

    cam_bin = cv2.dilate(
        cam_bin.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=1
    ).astype(np.float32)

    cam_bin = cv2.GaussianBlur(cam_bin, (0, 0), sigmaX=7, sigmaY=7)
    cam_bin = normalize01(cam_bin)

    out = cam2 * (0.35 + 0.65 * cam_bin)
    out = normalize01(out)

    final_thr = max(0.24, float(np.percentile(out, 58)))
    out[out < final_thr] *= 0.20
    out = cv2.GaussianBlur(out, (0, 0), sigmaX=2.2, sigmaY=2.2)
    return normalize01(out) if out.max() > 0 else out


def overlay_heatmap(img_rgb, cam, alpha=0.38):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)

    cam = np.clip(cam.astype(np.float32), 0.0, 1.0)
    eps = 1e-8
    cam_min = 0.26
    gamma = 1.10

    cam_mask = np.clip((cam - cam_min) / (1.0 - cam_min + eps), 0.0, 1.0)
    cam_mask = np.power(cam_mask, gamma)
    cam_mask = cv2.GaussianBlur(cam_mask, (0, 0), sigmaX=2.0, sigmaY=2.0)
    cam_mask = np.clip(cam_mask, 0.0, 1.0)

    heat = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)

    a = (alpha * cam_mask)[..., None]
    overlay = base * (1.0 - a) + heat * a
    return np.clip(overlay, 0, 255).astype(np.uint8)


def create_confusion_heatmap(cm, class_names):
    display_labels = [CM_DISPLAY.get(c, c.title()) for c in class_names]

    fig, ax = plt.subplots(figsize=(4.2, 3.4), dpi=160)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        ax=ax,
        cbar=True,
        square=True
    )

    ax.set_title("Confusion Matrix", fontsize=12, weight="bold", pad=8)
    ax.tick_params(axis="x", labelrotation=0, labelsize=9)
    ax.tick_params(axis="y", labelsize=9)

    fig.tight_layout()
    fig.canvas.draw()

    buf = np.asarray(fig.canvas.buffer_rgba())
    img = buf[:, :, :3]

    plt.close(fig)
    return img

def draw_card(draw, xy, radius=16, fill=(255,255,255), outline=(220,225,230)):
    x1, y1, x2, y2 = xy
    
    draw.rounded_rectangle(
        (x1+4, y1+4, x2+4, y2+4),
        radius=radius,
        fill=(240,240,240)
    )
    
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=radius,
        fill=fill,
        outline=outline,
        width=2
    )

def draw_text_clamped(draw, text, x, y, max_width, font):
    words = text.split()
    lines = []
    current = ""

    for w in words:
        test = current + " " + w if current else w
        bbox = draw.textbbox((0,0), test, font=font)
        if bbox[2] > max_width:
            lines.append(current)
            current = w
        else:
            current = test

    if current:
        lines.append(current)

    line_height = 26  

    for i, line in enumerate(lines):
        draw.text(
            (x, y + i * line_height),
            line,
            fill=(60,60,60),
            font=font
        )

    return y + len(lines) * line_height

def create_report(name, img, overlay, true_label, pred_label, probs, cm, metrics, class_names):

    SPACING_XS = 8
    SPACING_SM = 16
    SPACING_MD = 24
    SPACING_LG = 40
    SPACING_XL = 60

    CARD_PADDING = 20
    SECTION_GAP = 30

    icons = {
        "summary": load_icon("stethoscope.png"),
        "normal": load_icon("normal.png"),
        "file": load_icon("folder.png"),
        "check": load_icon("check.png"),
        "search": load_icon("search.png"),
        "chart": load_icon("bar-chart.png"),
        "trend": load_icon("trend.png"),
        "target": load_icon("target.png"),
        "pin": load_icon("pin.png"),
        "refresh": load_icon("refresh.png"),
        "balance": load_icon("balance.png"),
        "x-ray": load_icon("x-ray.png"),
        "virus": load_icon("virus.png"),
        "lungs": load_icon("lungs.png"),
        "score": load_icon("score.png"),
        "matrix": load_icon("matrix.png"),
        "precision": load_icon("precision.png"),
    }

    from datetime import datetime
    W, H = 1400, 1080
    canvas = Image.new("RGB", (W, H), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)

    title_font, section_font, text_font, info_font = get_report_fonts()

    header_height = 60

    draw.rectangle((0, 0, W, header_height), fill=(25, 45, 85))

    draw.text(
        (W//2, header_height // 2 - 2),
        "Medical Institute Diagnostic Platform | Nexus-Medical AI v2.8",
        fill=(255,255,255),
        font=section_font,
        anchor="mm"
    )

    title_y = header_height + 40   

    draw.text(
        (W//2, title_y),
        "Chest X-ray Grad-CAM Diagnostic Report",
        fill=(20,20,20),
        font=title_font,
        anchor="mm"
    )

    today = datetime.now().strftime("%d %b %Y")

    box_top = title_y + 30         
    box_bottom = box_top + 55      

    box = (200, box_top, W-200, box_bottom)

    draw_card(draw, box, radius=18, fill=(255,255,255), outline=(220,225,230))

    col_w = (box[2] - box[0]) // 3

    labels = [
        f"PATIENT ID: {name[:20]}",
        "CLINICIAN: AI System",
        f"DATE: {today}"
    ]

    box_y_center = (box[1] + box[3]) // 2

    for i, text in enumerate(labels):
        x_center = box[0] + i * col_w + col_w // 2

        draw.text(
            (x_center, box_y_center),
            text,
            fill=(80,85,90),        
            font=info_font,         
            anchor="mm"
        )

    for i in range(1, 3):
        x = box[0] + i * col_w
        draw.line(
            (x, box[1] + 10, x, box[3] - 10),
            fill=(210,210,210),
            width=2
        )

    top_y = box[3] + 50
    img_w, img_h = 420, 280
    gap = SPACING_XL
    total_width = img_w * 2 + gap
    start_x = (W - total_width) // 2

    left_x = start_x
    right_x = start_x + img_w + gap

    draw_card(draw, (left_x-20, top_y-20, left_x+img_w+20, top_y+img_h+70))
    draw_card(draw, (right_x-20, top_y-20, right_x+img_w+20, top_y+img_h+70))

    xray = Image.fromarray(img).resize((img_w, img_h))
    cam_img = Image.fromarray(overlay).resize((img_w, img_h))

    canvas.paste(xray, (left_x, top_y))
    canvas.paste(cam_img, (right_x, top_y))

    for x, text in [(left_x, "Chest X-ray"), (right_x, "Grad-CAM Map")]:
        bbox = draw.textbbox((0,0), text, font=text_font)
        w = bbox[2] - bbox[0]
        draw.text((x + (img_w - w)//2, top_y + img_h + 20),
                  text, fill=(50,50,50), font=text_font)

    panel_top = top_y + img_h + 90

    panel_margin = 80
    panel_gap = 40

    panel_width = (W - panel_margin*2 - panel_gap) // 2

    left_panel = (
        panel_margin,
        panel_top,
        panel_margin + panel_width,
        1040
    )

    right_panel = (
        left_panel[2] + panel_gap,
        panel_top,
        left_panel[2] + panel_gap + panel_width,
        1040
    )

    draw_card(draw, left_panel)
    draw_card(draw, right_panel)

    true_disp = DISPLAY.get(true_label, true_label.title())
    pred_disp = DISPLAY.get(pred_label, pred_label.title())
    conf = float(np.max(probs)) * 100.0

    left_block_x = left_panel[0] + 25
    right_limit = left_panel[2] - 25
    y = left_panel[1] + CARD_PADDING

    canvas.paste(icons["file"], (left_block_x, y), icons["file"])
    draw.text((left_block_x + 35, y),
            "Summary of Diagnostic Prediction",
            fill=(20,20,20), font=text_font)

    y += int(SPACING_SM * 1.7) 

    lines = [
        ("x-ray", f"Image ID: {name[:40]}"),
        ("search", f"True Label: {true_disp}"),
        ("summary", f"Diagnosis: {pred_disp}"),
        ("score", f"Model Confidence Score: {conf:.1f}%"),
    ]

    row_gap = int(SPACING_SM * 0.7)

    for icon_key, text in lines:
        canvas.paste(icons[icon_key], (left_block_x, y), icons[icon_key])
        y = draw_text_clamped(
            draw,
            text,
            left_block_x + 30,
            y,
            left_panel[2] - left_block_x - 60,
            info_font
        )
        y += row_gap

    y += SPACING_XS
    canvas.paste(icons["chart"], (left_block_x, y), icons["chart"])
    draw.text((left_block_x + 35, y),
          "Class Probability Breakdown",
          fill=(20,20,20), font=text_font)

    y += int(SPACING_SM * 1.7) 

    bar_x = left_block_x + 140
    bar_w = right_limit - bar_x - 120

    icon_map = {
        "covid": "virus",
        "normal": "normal",
        "pneumonia": "lungs"
    }

    row_height = 32

    for i, cls_name in enumerate(class_names):
        label = DISPLAY.get(cls_name, cls_name.title())
        icon_key = icon_map.get(cls_name.lower(), "chart")

        p = float(probs[i])
        color = CLASS_COLORS.get(cls_name, (120,120,120))

        row_y = y + i * row_height

        canvas.paste(
            icons[icon_key],
            (left_block_x, row_y),
            icons[icon_key]
        )

        draw.text(
            (left_block_x + 30, row_y),
            label,
            fill=(60, 60, 60),
            font=info_font
        )

        draw.rounded_rectangle(
            (bar_x, row_y+6, bar_x + bar_w, row_y+16),
            radius=6,
            fill=(230,235,240)
        )

        draw.rounded_rectangle(
            (bar_x, row_y+6, bar_x + int(bar_w*p), row_y+16),
            radius=6,
            fill=color
        )

        draw.text(
            (bar_x + bar_w + 10, row_y),
            f"{p*100:.1f}%",
            fill=(0, 0, 0),
            font=info_font
        )

    y += len(class_names) * row_height

    y += 15
    draw.text((left_block_x, y), "Legend", fill=(20,20,20), font=text_font)

    y += 25

    spacing = 160

    for i, cls_name in enumerate(class_names):
        label = DISPLAY.get(cls_name, cls_name.title())
        icon_key = icon_map.get(cls_name.lower(), "chart")

        x = left_block_x + i * spacing
        yy = y

        canvas.paste(icons[icon_key], (x, yy), icons[icon_key])

        draw.text(
            (x + 25, yy),
            label,
            fill=(60, 60, 60),  
            font=info_font
        )


    right_block_x = right_panel[0] + 25
    right_limit = right_panel[2] - 25
  
    acc = metrics["acc"] * 100.0
    precision = metrics["precision"] * 100.0
    recall = metrics["recall"] * 100.0
    f1 = metrics["f1"] * 100.0


    box_w = 85
    box_h = 75
    gap = 10

    metrics_data = [
        ("target", "Accuracy", acc),
        ("precision", "Precision", precision),
        ("refresh", "Recall", recall),
        ("balance", "F1 Score", f1),
    ]

    right_block_x = right_panel[0] + 25
    right_limit = right_panel[2] - 25
    ry = right_panel[1] + CARD_PADDING

    canvas.paste(icons["trend"], (right_block_x, ry), icons["trend"])
    draw.text((right_block_x + 35, ry),
          "Model Performance Metrics",
          fill=(20,20,20), font=text_font) 

    ry += SPACING_LG

    acc = metrics["acc"] * 100.0
    precision = metrics["precision"] * 100.0
    recall = metrics["recall"] * 100.0
    f1 = metrics["f1"] * 100.0

    metrics_data = [
        ("target", "Accuracy", acc),
        ("precision", "Precision", precision),
        ("refresh", "Recall", recall),
        ("balance", "F1 Score", f1),
    ]

    n = len(metrics_data)

    box_w = 110
    box_h = 95
    gap = 12

    total_w = n * box_w + (n - 1) * gap
    start_x = right_panel[0] + ((right_panel[2] - right_panel[0]) - total_w) // 2

    for i, (icon_key, title, value) in enumerate(metrics_data):
        bx = start_x + i * (box_w + gap)
        by = ry

        draw_card(
            draw,
            (bx, by, bx + box_w, by + box_h),
            fill=(240, 246, 255),
            outline=(200, 215, 235)
        )

        canvas.paste(
            icons[icon_key],
            (bx + box_w//2 - 12, by + 8),
            icons[icon_key]
        )

        bbox = draw.textbbox((0,0), title, font=info_font)
        tw = bbox[2] - bbox[0]

        draw.text(
            (bx + (box_w - tw)//2, by + 32),
            title,
            fill=(40,40,40),
            font=info_font
        )

        val_text = f"{value:.1f}%"
        bbox_val = draw.textbbox((0,0), val_text, font=text_font)
        vw = bbox_val[2] - bbox_val[0]

        draw.text(
            (bx + (box_w - vw)//2, by + 55),
            val_text,
            fill=(10, 50, 120),
            font=info_font
        )
   

    ry += box_h + 18

    canvas.paste(icons["matrix"], (right_block_x, ry), icons["matrix"])
    draw.text((right_block_x + 35, ry),
          "Confusion Matrix",
          fill=(20,20,20), font=text_font)

    ry += SPACING_MD

    panel_bottom = right_panel[3] - CARD_PADDING

    cm_box_x1 = right_block_x
    cm_box_y1 = ry 
    cm_box_x2 = right_limit
    cm_box_y2 = panel_bottom 

    draw.rounded_rectangle(
        (cm_box_x1, cm_box_y1, cm_box_x2, cm_box_y2),
        radius=14,
        fill=(240, 246, 255),
        outline=(200, 215, 235)
    )

    cm_img = create_confusion_heatmap(cm, class_names)
    cm_img = Image.fromarray(cm_img)

    orig_w, orig_h = cm_img.size

    padding = 8
    inner_w = (cm_box_x2 - cm_box_x1) - 2 * padding
    inner_h = (cm_box_y2 - cm_box_y1) - 2 * padding

    scale = min(inner_w / orig_w, inner_h / orig_h) * 1

    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    cm_img = cm_img.resize((new_w, new_h))

    offset_x = cm_box_x1 + ((cm_box_x2 - cm_box_x1) - new_w) // 2
    offset_y = cm_box_y1 + ((cm_box_y2 - cm_box_y1) - new_h) // 2 

    canvas.paste(cm_img, (offset_x, offset_y))

    return canvas

def resolve_device(device_arg: str):
    device_arg = device_arg.lower()

    if device_arg == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if device_arg == "cuda" and not torch.cuda.is_available():
        return "cpu"

    if device_arg == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return "cpu"

    return device_arg


def write_csv(rows, csv_path):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def choose_group_label(record, group_by):
    return record["pred_label"] if group_by == "pred" else record["true_label"]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--group-by", choices=["pred", "true"], default="pred")
    parser.add_argument("--target", choices=["pred", "true"], default="pred")
    parser.add_argument("--max-per-group", type=int, default=0, help="0 = save all images")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.38)

    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "reports_by_group"), exist_ok=True)

    device = resolve_device(args.device)

    model, model_name, class_names, img_size = load_model(args.ckpt, device)
    cam_engine = GradCAM(model, pick_target_layer(model, model_name))

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    dataset = ImageFolderWithPaths(
        os.path.join(args.splits, "test"),
        transform=tf
    )

    if dataset.classes != class_names:
        perm = [class_names.index(c) for c in dataset.classes]
        orig_forward = model.forward

        def forward_perm(x):
            logits = orig_forward(x)
            return logits[:, perm]

        model.forward = forward_perm
        class_names = dataset.classes

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    y_true = []
    y_pred = []
    records = []

    for imgs, labels, paths in loader:
        imgs = imgs.to(device)

        out = model(imgs)
        probs_batch = torch.softmax(out, dim=1)
        preds_batch = probs_batch.argmax(dim=1)

        for b in range(imgs.size(0)):
            img_tensor = imgs[b:b + 1]
            true_idx = int(labels[b].item())
            pred_idx = int(preds_batch[b].item())
            probs = probs_batch[b].detach().cpu().numpy()

            cam_target = pred_idx if args.target == "pred" else true_idx
            cam_map = cam_engine.generate(img_tensor, cam_target)

            path = paths[b]
            name = os.path.basename(path)

            raw = Image.open(path)
            raw = ImageOps.exif_transpose(raw).convert("RGB").resize((img_size, img_size))
            img_np = np.array(raw).astype(np.uint8)

            cam_disp = focus_cam_for_display(cam_map, img_np)
            overlay = overlay_heatmap(img_np, cam_disp, alpha=args.alpha)

            y_true.append(true_idx)
            y_pred.append(pred_idx)

            records.append({
                "name": name,
                "path": path,
                "img": cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY),
                "overlay": overlay,
                "true_idx": true_idx,
                "pred_idx": pred_idx,
                "true_label": class_names[true_idx],
                "pred_label": class_names[pred_idx],
                "correct": int(true_idx == pred_idx),
                "probs": probs
            })

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    metrics = {
        "acc": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0)
    }

    all_rows = []
    for r in records:
        row = {
            "name": r["name"],
            "path": r["path"],
            "true_label": r["true_label"],
            "pred_label": r["pred_label"],
            "correct": r["correct"]
        }
        for i, cls_name in enumerate(class_names):
            row[f"prob_{cls_name}"] = float(r["probs"][i])
        all_rows.append(row)

    write_csv(all_rows, os.path.join(args.out, "predictions_all.csv"))

    grouped = defaultdict(list)
    for r in records:
        disease = choose_group_label(r, args.group_by)
        status = "correct" if r["correct"] == 1 else "wrong"
        grouped[(disease, status)].append(r)

    selected_rows = []
    saved_count = 0

    for disease in class_names:
        for status in ["correct", "wrong"]:
            key = (disease, status)
            samples = grouped.get(key, [])
            if args.max_per_group > 0:
                samples = samples[:args.max_per_group]

            out_dir = os.path.join(
                args.out,
                "reports_by_group",
                safe_name(disease),
                status
            )
            os.makedirs(out_dir, exist_ok=True)

            for i, rec in enumerate(samples, start=1):
                img_gray_rgb = cv2.cvtColor(rec["img"], cv2.COLOR_GRAY2RGB)

                report = create_report(
                    rec["name"],
                    img_gray_rgb,
                    rec["overlay"],
                    rec["true_label"],
                    rec["pred_label"],
                    rec["probs"],
                    cm,
                    metrics,
                    class_names
                )

                save_name = (
                    f"{i:02d}"
                    f"__true-{safe_name(rec['true_label'])}"
                    f"__pred-{safe_name(rec['pred_label'])}"
                    f"__conf-{float(np.max(rec['probs'])):.3f}"
                    f"__{'correct' if rec['correct'] == 1 else 'wrong'}.png"
                )
                save_path = os.path.join(out_dir, save_name)

                report.save(save_path)
                saved_count += 1

                selected_rows.append({
                    "group_by": args.group_by,
                    "target_mode": args.target,
                    "disease_folder": disease,
                    "status": status,
                    "source_name": rec["name"],
                    "save_path": save_path,
                    "true_label": rec["true_label"],
                    "pred_label": rec["pred_label"],
                    "confidence": float(np.max(rec["probs"]))
                })

                print("Saved:", save_path)

    write_csv(selected_rows, os.path.join(args.out, "selected_examples.csv"))

    print("\n=== DONE ===")
    print("Model:", model_name)
    print("Classes:", class_names)
    print("Image size:", img_size)
    print("Accuracy:", f"{metrics['acc']:.4f}")
    print("Macro Precision:", f"{metrics['precision']:.4f}")
    print("Macro Recall:", f"{metrics['recall']:.4f}")
    print("Macro F1:", f"{metrics['f1']:.4f}")
    print("Saved reports:", saved_count)
    print("Output root:", args.out)
    print("Grouped reports:", os.path.join(args.out, "reports_by_group"))
    print("All predictions CSV:", os.path.join(args.out, "predictions_all.csv"))
    print("Selected examples CSV:", os.path.join(args.out, "selected_examples.csv"))


if __name__ == "__main__":
    main()