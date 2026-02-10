from abc import ABC, abstractmethod
from typing import Any, Dict, List


class ImageMatcher(ABC):
    @abstractmethod
    def match(self, image_to_match: str, image_paths: List[str]) -> Dict[str, Any]:
        """Match an image against a list of images and return results."""
        raise NotImplementedError
