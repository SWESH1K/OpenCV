from tkinter import Tk, filedialog, messagebox, Button, Label, Toplevel
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# pip install opencv-python scikit-image matplotlib

# --- File selector ---
root = Tk()
root.option_add("*Font", "Arial 16")  # Global font for all widgets
root.title("Noise Removal Techniques")
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Select an image",
    filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
)
if not file_path:
    print("No image selected.")
    exit()

img = cv.imread(file_path)

# --- SSIM & PSNR ---
def compute_ssim(original, denoised):
    original_rgb = cv.cvtColor(original, cv.COLOR_BGR2RGB)
    denoised_rgb = cv.cvtColor(denoised, cv.COLOR_BGR2RGB)
    height, width = original_rgb.shape[:2]
    win_size = min(7, height, width)
    return ssim(original_rgb, denoised_rgb, channel_axis=-1, data_range=255, win_size=win_size)

def compute_psnr(original, denoised):
    mse = np.mean((original - denoised) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10((255 ** 2) / mse)

# --- Noise Functions ---
def add_salt_pepper_noise(image, salt_prob=0.02, pepper_prob=0.02):
    noisy = np.copy(image)
    total_pixels = image.size // image.shape[2]
    num_salt = np.ceil(salt_prob * total_pixels)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape[:2]]
    noisy[coords[0], coords[1], :] = 255
    num_pepper = np.ceil(pepper_prob * total_pixels)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape[:2]]
    noisy[coords[0], coords[1], :] = 0
    return noisy

def add_gaussian_noise(image, mean=0, sigma=20):
    gauss = np.random.normal(mean, sigma, image.shape).astype('float32')
    noisy = image.astype('float32') + gauss
    return np.clip(noisy, 0, 255).astype('uint8')

def add_speckle_noise(image, mean=0, sigma=0.2):
    gauss = np.random.normal(mean, sigma, image.shape).astype('float32')
    noisy = image.astype('float32') + image.astype('float32') * gauss
    return np.clip(noisy, 0, 255).astype('uint8')

def add_poisson_noise(image):
    vals = len(np.unique(image))
    vals = 2 ** np.ceil(np.log2(vals))
    noisy = np.random.poisson(image.astype(np.float32) * 255.0 / vals) * (vals / 255.0)
    return np.clip(noisy, 0, 255).astype('uint8')

def add_uniform_noise(image, low=-30, high=30):
    uniform_noise = np.random.uniform(low, high, image.shape).astype('float32')
    noisy = image.astype('float32') + uniform_noise
    return np.clip(noisy, 0, 255).astype('uint8')

# --- GUI for selecting noise and denoising methods ---
noise_options = ["salt_pepper", "gaussian", "speckle", "poisson", "uniform"]
denoise_options = {
    "salt_pepper": ["median", "gaussian", "bilateral", "nl_means"],
    "gaussian":  ["median", "gaussian", "bilateral", "nl_means"],
    "speckle":  ["median", "gaussian", "bilateral", "nl_means"],
    "poisson":  ["median", "gaussian", "bilateral", "nl_means"],
    "uniform":  ["median", "gaussian", "bilateral", "nl_means"]
}

selected_noise = None
selected_denoise = None

def choose_denoise(noise_type):
    def set_denoise(choice):
        global selected_denoise
        selected_denoise = choice
        denoise_window.destroy()
        apply_processing()

    denoise_window = Toplevel(root)
    denoise_window.option_add("*Font", "Arial 16")
    denoise_window.geometry("400x400")
    denoise_window.title("Choose Denoising Method")

    Label(denoise_window, text=f"Select denoising method for {noise_type}:").pack(pady=20)
    for method in denoise_options[noise_type]:
        Button(denoise_window, text=method.capitalize(), width=25, height=2,
               command=lambda m=method: set_denoise(m)).pack(pady=10)

def choose_noise(noise_type):
    global selected_noise
    selected_noise = noise_type
    noise_window.destroy()
    choose_denoise(noise_type)

def apply_processing():
    # --- Add Noise ---
    if selected_noise == "salt_pepper":
        noisy_img = add_salt_pepper_noise(img)
    elif selected_noise == "gaussian":
        noisy_img = add_gaussian_noise(img)
    elif selected_noise == "speckle":
        noisy_img = add_speckle_noise(img)
    elif selected_noise == "poisson":
        noisy_img = add_poisson_noise(img)
    elif selected_noise == "uniform":
        noisy_img = add_uniform_noise(img)

    # --- Apply Denoising ---
    if selected_denoise == "median":
        denoised = cv.medianBlur(noisy_img, 5)
    elif selected_denoise == "gaussian":
        denoised = cv.GaussianBlur(noisy_img, (5, 5), 1.5)
    elif selected_denoise == "bilateral":
        denoised = cv.bilateralFilter(noisy_img, d=9, sigmaColor=75, sigmaSpace=75)
    elif selected_denoise == "nl_means":
        denoised = cv.fastNlMeansDenoisingColored(noisy_img, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)
    else:
        messagebox.showerror("Error", "Invalid denoising method selected.")
        return

    # --- Metrics ---
    ssim_val = compute_ssim(img, denoised)
    psnr_val = compute_psnr(img, denoised)

    # --- Show results ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    axes[0].imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    axes[0].set_title("Original", fontsize=18)
    axes[1].imshow(cv.cvtColor(noisy_img, cv.COLOR_BGR2RGB))
    axes[1].set_title(f"{selected_noise.capitalize()} Noise", fontsize=18)
    axes[2].imshow(cv.cvtColor(denoised, cv.COLOR_BGR2RGB))
    axes[2].set_title(f"{selected_denoise.capitalize()} Denoised\nSSIM: {ssim_val:.4f}, PSNR: {psnr_val:.2f} dB", fontsize=16)

    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.show()

# --- Initial GUI for noise selection ---
noise_window = Tk()
noise_window.option_add("*Font", "Arial 16")
noise_window.geometry("400x450")
noise_window.title("Choose Noise Type")

Label(noise_window, text="Select noise type to add:").pack(pady=20)
for noise in noise_options:
    Button(noise_window, text=noise.capitalize(), width=25, height=2,
           command=lambda n=noise: choose_noise(n)).pack(pady=10)

noise_window.mainloop()
