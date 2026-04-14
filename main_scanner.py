import cv2
import numpy as np
import pytesseract
from imutils.perspective import four_point_transform
from fpdf import FPDF

# where the tesseract.exe is located.
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def resizer(image, width=500):
    h, w, c = image.shape
    height = int((h / w) * width)
    resized_image = cv2.resize(image, (width, height))
    return resized_image, (width, height)

def document_scanner(image_path):
    # 1. Load Image
    img_orig = cv2.imread(image_path)
    if img_orig is None:
        return None, "Error: Could not find image. Check your path!"
    
    # 2. Pre-processing for detection
    img_re, size = resizer(img_orig, width=1000)
    gray = cv2.cvtColor(img_re, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blur, 75, 200)
    
    # 3. Find Boundaries
    kernel = np.ones((5, 5), np.uint8)
    closing = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(closing, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    four_points = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            four_points = np.squeeze(approx)
            break

    if four_points is None:
        return None, "Could not detect a 4-cornered document."

    # 4. Perspective Transform (Warp)
    multiplier = img_orig.shape[1] / size[0]
    four_points_orig = (four_points * multiplier).astype(int)
    warped = four_point_transform(img_orig, four_points_orig)

    # 5. Enhance for OCR 
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(warped_gray, (3, 3), 0)

    enhanced = cv2.adaptiveThreshold(blurred, 255, 
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 31, 15)
    
    enhanced = cv2.medianBlur(enhanced, 3)

    # 6. OCR Text Extraction
    text = pytesseract.image_to_string(enhanced, config='--psm 3 --oem 3')
    
    return enhanced, text

# --- RUN THE PROGRAM ---

if __name__ == "__main__":
    image_path = r'images/img3.jpeg' 
    scanned_doc, extracted_text = document_scanner(image_path)
    
    if scanned_doc is not None:
        print("\n--- OCR RESULTS ---")
        print(extracted_text)
        
        # --- PDF CONVERSION ---
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        
        clean_text = extracted_text.encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 10, txt=clean_text)
        
        # Save the PDF
        pdf_output_path = "Scanned_Result.pdf"
        pdf.output(pdf_output_path)
        print(f"\n✅ Success! PDF saved as: {pdf_output_path}")

        # Show the image
        cv2.imshow("Scanned Document", scanned_doc)
        cv2.waitKey(0)
        cv2.destroyAllWindows()