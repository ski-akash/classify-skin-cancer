import os
import ImageProcessing
# Get the current working directory
img_dir = "D:\Projects\Skin Cancer Detection\\archive\HAM10000_images_part_2"

# Get the list of all files and directories in the current working directory
directories = os.listdir(img_dir)
fldrname = 'Processed'
# Print the list of directories
print("Directories in the current working directory:")
for file in directories:
   filename = file.split('.')[0]
   fldrpath = f'{fldrname}\{filename}'

   if not os.path.exists(fldrpath):
      os.makedirs(fldrpath)

   print(f'{img_dir}\{file}')
   print(f'Image Dir : {img_dir}')
   print(f'Folder path : {fldrpath}')
   print(f'Filename : {filename}')
   ImageProcessing.process(f'{img_dir}\{file}',fldrpath, filename)
   
