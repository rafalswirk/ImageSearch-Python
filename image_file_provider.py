import glob
import os


class ImageFileProvider:
    def __init__(self, data_dir, extensions=None):
        self.data_dir = data_dir
        self.extensions = extensions or ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.dng', '*.pef', '*.nef']

    def get_image_paths(self):
        """Get all image files recursively from directory."""
        image_files = []
        
        # Convert glob patterns to extensions for os.walk
        exts = []
        for pattern in self.extensions:
            ext = pattern.replace('*', '')
            exts.append(ext.lower())
            exts.append(ext.upper())
        
        # Walk directory tree recursively
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if any(file.endswith(ext) for ext in exts):
                    image_files.append(os.path.join(root, file))
        
        # Remove duplicates and sort
        image_files = list(set(image_files))
        image_files.sort()

        return [os.path.abspath(path) for path in image_files]
