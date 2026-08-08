import pandas as pd
import shutil
import os

# Load the Excel file
df = pd.read_csv("D:\Projects\Skin Cancer Detection\\archive\HAM10000_metadata.csv")

columns = ['image_id', 'dx']
column_values = df[columns].values.tolist()
count = 0

for imgid, category in column_values:
   src_folder = f'D:\Projects\Skin Cancer Detection\Processed\Processed Part 2\{imgid}'
   dst_folder = f'D:\Projects\Skin Cancer Detection\Test\\{category}\\{imgid}'
   if os.path.exists(src_folder):
      shutil.copytree(src_folder, dst_folder)
      count += 1
      print(f'{count}. {imgid} => {category}')
