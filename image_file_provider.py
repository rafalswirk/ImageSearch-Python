import glob
import os


class ImageFileProvider:
    def __init__(self, data_dir, extensions=None):
        self.data_dir = data_dir
        self.extensions = extensions or ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.dng', '*.pef', '*.nef']

    def get_image_paths(self):
        image_files = []

        for ext in self.extensions:
            image_files.extend(glob.glob(os.path.join(self.data_dir, ext)))
            image_files.extend(glob.glob(os.path.join(self.data_dir, ext.upper())))

        # Remove duplicates (Windows is case-insensitive)
        image_files = list(set(image_files))
        image_files.sort()

        return [os.path.abspath(path) for path in image_files]
