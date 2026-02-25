from PIL import Image
import numpy as np
import os

BASE = os.path.join(os.path.dirname(__file__), '..', 'Offroad_Segmentation_Training_Dataset', 'Offroad_Segmentation_Training_Dataset', 'train')
MASK_DIR = os.path.join(BASE, 'Segmentation')
COLOR_DIR = os.path.join(MASK_DIR, 'colorized')

def inspect(path, n=5):
    files = [f for f in os.listdir(path) if f.lower().endswith('.png')]
    files = sorted(files)[:n]
    for f in files:
        p = os.path.join(path, f)
        im = Image.open(p) 
        arr = np.array(im)
        print('FILE:', p)
        print('  mode:', im.mode)
        print('  shape:', arr.shape, 'dtype:', arr.dtype)
        if im.mode == 'P':
            print('  palette present; converting to indices')
            vals = np.unique(arr)
            print('  unique indices count:', len(vals), 'sample:', vals[:10])
        elif im.mode in ('L','I'):
            vals = np.unique(arr)
            print('  unique values count:', len(vals), 'min/max:', vals.min(), vals.max())
            print('  some values >255:', np.any(vals>255))
            print('  sample values:', vals[:20])
        elif im.mode == 'RGB':
            # look for distinct colors
            colors = np.unique(arr.reshape(-1, arr.shape[2]), axis=0)
            print('  unique RGB colors count:', len(colors))
            if len(colors) <= 50:
                print('  colors (first 20):', colors[:20])
            # check if encoding R,G,B -> integer >255
            flat = arr.reshape(-1,3)
            ints = flat[:,0].astype(np.uint32) + (flat[:,1].astype(np.uint32)<<8) + (flat[:,2].astype(np.uint32)<<16)
            uints = np.unique(ints)
            print('  unique encoded-int count:', len(uints), 'min/max:', uints.min(), uints.max())
            print('  any encoded value >255:', np.any(uints>255))
        else:
            vals = np.unique(arr.reshape(-1))
            print('  unknown mode unique values count:', len(vals), 'sample:', vals[:20])
        print('')

if __name__ == '__main__':
    print('Inspecting first 5 masks in Segmentation/')
    inspect(MASK_DIR, n=5)
    if os.path.isdir(COLOR_DIR):
        print('Inspecting first 5 masks in Segmentation/colorized/')
        inspect(COLOR_DIR, n=5)
    else:
        print('No colorized folder found.')
