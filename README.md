# Automated Document Scanner & OCR Enhancement

A Python-based computer vision application that transforms photos of documents into "scanned-style" high-contrast images and extracts the text into a downloadable PDF.

## Key Features

* **Intelligent Edge Detection:** Uses Canny Edge Detection and Contour Approximation to find the document boundaries within a cluttered background.

* **Perspective Correction:** Applies a 4-point perspective transform to "flatten" slanted or angled photos into a perfect top-down view.

* **Advanced Image Cleaning:**  **Adaptive Gaussian Thresholding:** Dynamically handles uneven lighting.

* **Median Blurring:** Removes digital noise and "salt-and-pepper" artifacts.

* **Gaussian Smoothing:** Softens fonts to improve OCR character recognition.

* **OCR Integration:** Uses Tesseract’s LSTM Neural Network engine to recognize text with high accuracy.

* **PDF Automation:** Automatically converts extracted text into a clean .pdf file using fpdf.

## Tech Stack

* **OpenCV:** Image processing and perspective warping.

* **PyTesseract:** Optical Character Recognition (OCR) engine.

* **Imutils:** Simplifies coordinate manipulation.

* **NumPy:** Efficient matrix operations for image arrays.

* **FPDF:** PDF generation.

## Project Logic Flow

* **Resize & Grayscale:** Optimizes processing speed and removes color noise.

* **Canny Edging:** Highlights the borders of the paper.

* **Contour Mapping:** Detects the four corners of the document.

* **Warping:** Stretches the selected area into a standard rectangular format.

* **Binarization:** Converts the image to high-contrast black and white.

* **OCR & PDF:** Reads the text and writes it to a file.