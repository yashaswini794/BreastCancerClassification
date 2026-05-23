#!/usr/bin/env python3
"""
Heuristic mammogram analyzer (best-effort, non-diagnostic).
Outputs a report per image in the user's required format.
Requires: Pillow, numpy
Run: python scripts/mammo_heuristic_analysis.py --root "d:/fyp/01_Radiological_Images" --limit 100
"""
import argparse
import csv
import os
from PIL import Image
import numpy as np
from collections import deque, defaultdict


def load_image(path, max_side=1024):
    img = Image.open(path).convert('L')
    w,h = img.size
    scale = 1.0
    if max(w,h) > max_side:
        scale = max_side / float(max(w,h))
        img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
    arr = np.array(img).astype(np.float32)
    return arr, scale


def otsu_threshold(arr):
    hist, bins = np.histogram(arr.flatten(), bins=256, range=(0,255))
    total = arr.size
    sum_total = np.dot(np.arange(256), hist)
    sumB = 0.0
    wB = 0.0
    max_var = 0.0
    thresh = 0
    for i in range(256):
        wB += hist[i]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break
        sumB += i * hist[i]
        mB = sumB / wB
        mF = (sum_total - sumB) / wF
        varBetween = wB * wF * (mB - mF) ** 2
        if varBetween > max_var:
            max_var = varBetween
            thresh = i
    return thresh


def largest_cc(mask):
    h,w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best_label = None
    best_area = 0
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]
    for y in range(h):
        for x in range(w):
            if mask[y,x] and not visited[y,x]:
                q = deque()
                q.append((y,x))
                visited[y,x]=True
                area=0
                coords=[]
                while q:
                    cy,cx = q.popleft()
                    area+=1
                    coords.append((cy,cx))
                    for dy,dx in dirs:
                        ny,nx = cy+dy, cx+dx
                        if 0<=ny<h and 0<=nx<w and mask[ny,nx] and not visited[ny,nx]:
                            visited[ny,nx]=True
                            q.append((ny,nx))
                if area>best_area:
                    best_area=area
                    best_label=coords
    comp_mask = np.zeros_like(mask, dtype=bool)
    if best_label:
        for (y,x) in best_label:
            comp_mask[y,x]=True
    return comp_mask


def connected_components(binary, min_area=1, max_area=10**9):
    h,w = binary.shape
    visited = np.zeros_like(binary, dtype=bool)
    comps = []
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]
    for y in range(h):
        for x in range(w):
            if binary[y,x] and not visited[y,x]:
                q = deque()
                q.append((y,x))
                visited[y,x]=True
                coords=[]
                while q:
                    cy,cx = q.popleft()
                    coords.append((cy,cx))
                    for dy,dx in dirs:
                        ny,nx = cy+dy, cx+dx
                        if 0<=ny<h and 0<=nx<w and binary[ny,nx] and not visited[ny,nx]:
                            visited[ny,nx]=True
                            q.append((ny,nx))
                area = len(coords)
                if min_area<=area<=max_area:
                    comps.append(coords)
    return comps


def perimeter_of_coords(coords):
    # approximate perimeter by counting boundary pixels
    s = set(coords)
    perim = 0
    for (y,x) in coords:
        for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
            if (y+dy,x+dx) not in s:
                perim += 1
    return perim


def analyze_image(path, report_path):
    arr, scale = load_image(path)
    arr_u8 = np.clip(arr,0,255).astype(np.uint8)
    mean = float(arr_u8.mean())
    std = float(arr_u8.std())
    thresh = otsu_threshold(arr_u8)
    breast_mask = arr_u8 > thresh//2  # conservative mask
    breast_mask = largest_cc(breast_mask)
    breast_area = breast_mask.sum()
    if breast_area==0:
        report = 'No breast tissue detected or image cannot be analyzed.'
        summary = {
            'image_path': path,
            'report_path': report_path,
            'classification': 'UNKNOWN',
            'confidence': 0,
            'bi_rads': '',
            'image_quality': 'Poor',
            'key_findings': report,
            'radiologist_review_required': 'YES',
        }
        return report, summary
    breast_mean = arr[breast_mask].mean()
    # calcification candidates: very bright small pixels
    bright = (arr_u8 > (breast_mean + 2*std))
    # restrict to breast area
    bright = bright & breast_mask
    small_blobs = connected_components(bright, min_area=1, max_area=200)
    calc_count = len(small_blobs)
    # cluster detection: group blobs by proximity
    cluster_found = False
    if calc_count>=5:
        # build centroids
        cents = []
        for c in small_blobs:
            ys = [p[0] for p in c]
            xs = [p[1] for p in c]
            cents.append((int(np.mean(ys)), int(np.mean(xs))))
        # simple clustering: any 5 within 50 px box
        for i in range(len(cents)):
            cx,cy = cents[i]
            nearby = sum(1 for (yy,xx) in cents if abs(yy-cx)<=50 and abs(xx-cy)<=50)
            if nearby>=5:
                cluster_found=True
                break
    # mass candidates: medium bright regions
    mass_bin = (arr_u8 > (breast_mean + 0.5*std)) & breast_mask
    masses = connected_components(mass_bin, min_area=200, max_area=50000)
    suspicious_mass=False
    benign_mass=False
    mass_descriptions=[]
    for m in masses:
        area = len(m)
        perim = perimeter_of_coords(m)
        compactness = perim**2 / (4*np.pi*area+1e-6)
        # compactness near 1 is circle; higher means irregular
        if compactness>25:
            suspicious_mass=True
            mass_descriptions.append((area, 'irregular/spiculated-like'))
        else:
            benign_mass=True
            mass_descriptions.append((area, 'rounded/well-circumscribed'))
    # decide classification
    primary='NORMAL'
    confidence=60
    birads='1'
    if cluster_found or suspicious_mass:
        primary='MALIGNANT'
        confidence=85 if cluster_found or suspicious_mass else 70
        birads='5' if suspicious_mass else '4C'
    elif benign_mass or calc_count>0:
        primary='BENIGN'
        confidence=70
        birads='2'
    else:
        primary='NORMAL'
        confidence=80
        birads='1'
    # image quality
    iq='Good'
    if arr_u8.std()<10:
        iq='Poor'
    elif arr_u8.std()<25:
        iq='Fair'
    # key findings text
    findings=[]
    if cluster_found:
        findings.append('Clustered fine high-density foci (probable microcalcifications)')
    if calc_count>0 and not cluster_found:
        findings.append(f'{calc_count} small bright foci (possible coarse calcifications)')
    for area,desc in mass_descriptions:
        findings.append(f'Mass-like region area ~{area} px ({desc})')
    if not findings:
        findings.append('No discrete masses or suspicious calcification clusters detected')
    # location heuristic - center of mass of bright area
    loc='central/unspecified'
    try:
        ys, xs = np.where(breast_mask)
        com = (int(xs.mean()), int(ys.mean()))
        loc=f'around pixel ({com[0]},{com[1]}) in resized image'
    except:
        pass
    # build standardized output
    out = []
    out.append(f'PRIMARY CLASSIFICATION: {primary}')
    out.append(f'\nCONFIDENCE SCORE: {int(confidence)}%')
    out.append(f'\nBI-RADS CATEGORY: {birads}')
    out.append(f'\nIMAGE QUALITY: {iq}')
    out.append('\nKEY FINDINGS:')
    for i,f in enumerate(findings, start=1):
        out.append(f'{i}. {f} (location: {loc})')
    out.append('\nANALYSIS REASONING:')
    out.append('The algorithm used breast masking, bright-spot detection, and region morphology heuristics to evaluate masses and calcifications.')
    out.append('\nDIFFERENTIAL CONSIDERATIONS:')
    out.append('Benign calcifications, fat necrosis, postoperative scarring; malignant features favored if clustered fine calcifications or highly irregular/spiculated masses are present.')
    out.append('\nCLINICAL RECOMMENDATION:')
    recs=[]
    if primary=='MALIGNANT':
        recs=['Urgent radiologist/clinician consultation','Diagnostic ultrasound recommended','Biopsy consideration']
    elif primary=='BENIGN':
        recs=['Short-interval follow-up (3-6 months) or diagnostic ultrasound recommended']
    else:
        recs=['Routine screening follow-up']
    for r in recs:
        out.append(f'- {r}')
    out.append('\nLIMITATIONS & CAVEATS:')
    out.append('Automated heuristic analysis only; image resizing and lack of clinical priors reduce reliability. Radiologist confirmation required.')
    out.append('\nRADIOLOGIST REVIEW REQUIRED: ' + ('YES' if primary=='MALIGNANT' else 'NO'))

    summary = {
        'image_path': path,
        'classification': primary,
        'confidence': int(confidence),
        'bi_rads': birads,
        'image_quality': iq,
        'key_findings': ' | '.join(findings),
        'radiologist_review_required': 'YES' if primary=='MALIGNANT' else 'NO',
        'report_path': report_path,
    }
    return '\n'.join(out), summary


def write_csv_summary(outdir, rows):
    if not rows:
        return
    csv_path = os.path.join(outdir, 'summary.csv')
    fieldnames = [
        'image_path',
        'report_path',
        'classification',
        'confidence',
        'bi_rads',
        'image_quality',
        'radiologist_review_required',
        'key_findings',
    ]
    with open(csv_path, 'w', newline='', encoding='utf8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--limit', type=int, default=None,
                   help='Maximum number of images to process; omit for the full dataset.')
    args = p.parse_args()
    outdir = os.path.join(os.getcwd(), 'analysis_reports')
    os.makedirs(outdir, exist_ok=True)
    count=0
    summaries = []
    for dirpath,_,filenames in os.walk(args.root):
        for fn in filenames:
            if fn.lower().endswith(('.png','.jpg','.jpeg','.tiff','.tif')):
                path = os.path.join(dirpath,fn)
                rel = os.path.relpath(path, args.root)
                safe = rel.replace(os.sep,'__')
                report_path = os.path.join(outdir, safe + '.txt')
                try:
                    report, summary = analyze_image(path, report_path)
                except Exception as e:
                    report = f'ERROR analyzing {path}: {e}'
                    summary = {
                        'image_path': path,
                        'report_path': report_path,
                        'classification': 'ERROR',
                        'confidence': 0,
                        'bi_rads': '',
                        'image_quality': '',
                        'key_findings': str(e),
                        'radiologist_review_required': 'YES',
                    }
                with open(report_path, 'w', encoding='utf8') as f:
                    f.write(f'Image: {path}\n\n')
                    f.write(report or 'No breast area detected')
                summaries.append(summary)
                count+=1
                if args.limit is not None and count>=args.limit:
                    write_csv_summary(outdir, summaries)
                    print(f'Processed {count} images, reports in {outdir}/ summary.csv created')
                    return
    write_csv_summary(outdir, summaries)
    print(f'Processed {count} images, reports in {outdir}/ summary.csv created')

if __name__=='__main__':
    main()
