import cv2
import os
import random
import numpy as np

def display_images(qualified_folder, defective_folder, rows=3, cols=4):
    """Display random images from qualified and defective folders in a grid layout"""
    
    # Get all image files from qualified folder
    qualified_images = [os.path.join(qualified_folder, f) for f in os.listdir(qualified_folder) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    # Get all image files from defective folder  
    defective_images = [os.path.join(defective_folder, f) for f in os.listdir(defective_folder) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    # Calculate total images needed and half for each class
    total_images = rows * cols
    half = total_images // 2
    
    # Randomly sample images from each folder
    qualified_selected = random.sample(qualified_images, half)
    defective_selected = random.sample(defective_images, half)
    
    # Combine images with labels
    all_images = []
    for img_path in qualified_selected:
        all_images.append((img_path, 1))  # label 1 for qualified images
    
    for img_path in defective_selected:
        all_images.append((img_path, 0))  # label 0 for defective images
    
    # Shuffle the combined list
    random.shuffle(all_images)
    
    # Read first image to get dimensions
    sample_img = cv2.imread(all_images[0][0])
    img_height, img_width = sample_img.shape[:2]
    
    # Set margins for layout
    horizontal_margin = 40  
    vertical_margin = 60    
    title_height = 30       
    
    # Calculate canvas size
    canvas_width = cols * img_width + (cols + 1) * horizontal_margin
    canvas_height = rows * img_height + (rows + 1) * vertical_margin
    # Create white background canvas
    canvas = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255
    
    # Place each image on the canvas
    for idx, (img_path, label) in enumerate(all_images):
        if idx >= total_images:
            break
            
        # Calculate grid position
        row = idx // cols
        col = idx % cols
        
        # Read image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Fail to read the image: {img_path}")
            continue
        
        # Resize if needed
        if img.shape[:2] != (img_height, img_width):
            img = cv2.resize(img, (img_width, img_height))
        
        # Calculate image position on canvas
        x_start = col * img_width + (col + 1) * horizontal_margin
        y_start = row * img_height + (row + 1) * vertical_margin
        x_end = x_start + img_width
        y_end = y_start + img_height
        
        # Place image on canvas
        canvas[y_start:y_end, x_start:x_end] = img
        
        # Add label text above image
        label_text = f"Label is {label}"
        color = (0, 0, 0)  
        
        # Calculate text position
        label_y = y_start - (vertical_margin - title_height) // 2
        # Get text size for centering
        text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        # Center text horizontally
        text_x = x_start + (img_width - text_size[0]) // 2
        # Draw text on canvas
        cv2.putText(canvas, label_text, 
                   (text_x, label_y + text_size[1] // 2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    return canvas


if __name__ == "__main__":
    qualified_folder = "../castingimagedata/ok_front"  # Qualified products folder
    defective_folder = "../castingimagedata/def_front"  # Defective products folder
    
    # Generate the display canvas
    result_canvas = display_images(qualified_folder, defective_folder)
    
    # Display the result
    cv2.imshow("Product Image Display", result_canvas)
    
    # Wait for ESC key to close
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  
            break
    
    cv2.destroyAllWindows()
    
    # Save result to file
    cv2.imwrite("Q3.1_product_display_result.png", result_canvas)