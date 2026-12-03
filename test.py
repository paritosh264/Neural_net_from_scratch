import cv2
import numpy as np
from scipy.ndimage import shift

data = np.load("mnist_model.npz")
W1 = data["W1"]
b1 = data["b1"]
W2 = data["W2"]
b2 = data["b2"]


def ReLU(Z): return np.maximum(Z, 0)

def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    expZ = np.exp(Z)
    return expZ / np.sum(expZ, axis=0, keepdims=True)

def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1 @ X + b1
    A1 = ReLU(Z1)
    Z2 = W2 @ A1 + b2
    A2 = softmax(Z2)
    return A2


drawing = False
prev_x, prev_y = -1, -1

canvas = np.ones((500, 500), dtype=np.uint8) * 255

def draw(event, x, y, flags, param):
    global drawing, prev_x, prev_y

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        prev_x, prev_y = x, y

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.line(canvas, (prev_x, prev_y), (x, y), 0, 60)  # thinner stroke
        prev_x, prev_y = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

cv2.namedWindow("Draw Digit")
cv2.setMouseCallback("Draw Digit", draw)


def preprocess(img):
    # Invert (draw black on white -> white on black like MNIST)
    img = 255 - img

    # Step 2: Blur BEFORE thresholding for anti-aliasing
    img = cv2.GaussianBlur(img, (7, 7), 0)

    # Step 3: Find bounding box from blurred img directly (no adaptive thresh)
    coords = np.column_stack(np.where(img > 30))  # threshold to find digit pixels
    if coords.size == 0:
        return None

    # Crop tight
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    digit = img[y_min:y_max+1, x_min:x_max+1]

#    Resize to 20x20 preserving aspect ratio
    h, w = digit.shape
    if h > w:
        new_h, new_w = 20, max(1, int(w * 20 / h))
    else:
        new_w, new_h = 20, max(1, int(h * 20 / w))

    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

 
    # Place centered in 28x28
    canvas28 = np.zeros((28, 28), dtype=np.float32)
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2
    canvas28[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = digit

   
    total = np.sum(canvas28)
    if total > 0:
        cy = (canvas28 * np.arange(28).reshape(-1, 1)).sum() / total
        cx = (canvas28 * np.arange(28)).sum() / total
        canvas28 = shift(canvas28, shift=(int(14-cy), int(14-cx)), mode='constant')

    #  Normalize — NO noise, NO aggressive scaling
    canvas28 = canvas28 / 255.0

    if np.sum(canvas28) < 5:
        return None

    return canvas28.reshape(784, 1), canvas28


while True:
    cv2.imshow("Draw Digit", canvas)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        canvas[:] = 255

    elif key == ord('s'):
        result = preprocess(canvas.copy())

        if result is None:
            print(" Draw something clearer")
            continue

        img, debug_img = result

        A2 = forward_prop(W1, b1, W2, b2, img)
        pred = np.argmax(A2)
        confidence = np.max(A2)

        if confidence < 0.6:
            print("Not confident")
        else:
            print(f" Prediction: {pred} | Confidence: {confidence:.2f}")

       
        cv2.imshow("MNIST Input", debug_img)

        # Display prediction
        cv2.putText(canvas, str(pred), (50,100),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0,), 5)

    elif key == 27:
        break

cv2.destroyAllWindows()

