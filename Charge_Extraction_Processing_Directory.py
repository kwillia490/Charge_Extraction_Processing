"""
Created over various days. Approved on Thu June 26 14:35:00 2025

@author: Dr. Kyle Ian Williamson, Postdoctoral Fellow, ORISE, Hosted at USACE ERDC-EL
@email: kyle.i.williamson@erdc.dren.mil

This script was created to take the point cloud charge points found in the output of a
Gaussian QM calculation using the following input (Thanks to Dr. Ashlyn Koval for suggesting this command):

#p mp2/6-311g(d,p) pop=mk iop(6/33=2,6/41=10,6/42=17) scf=tight prop=FitCharge

This generate results that can be used to create an XYZ array of points in space (point cloud) along with 
ESP charges for that point in three dimensional space. This code takes that data
from a TXT file generated from a shell script, loads columns into a usable dictionary by 
filename, extracts the interior surface points from said dictionary, and finally processes and 
saves the average of squared charges of the interior surface points into a CSV file. Note that 
this can be done for several TXT files (or other file types with slight adjustment for that matter),
which makes processing large datasets simpler. 

This endevour was taken on under the direction of Dr. Timothy C. Schutt, who had the patience to 
describe the issue and desired end result several times. While many would say this task is too
dificult for the percieved payoff, I prefer to think of this mini-project as my attempt to live
up the USACE motto of Essayons ("Let us try"). 

Note that coding is not my primary skill, so some level of "vibe coding" (using AI model assistance)
occurred to arrive at the current code. No data was shared with these AI model assistants, as I 
mostly asked the models questions about Python while going down various rabbit holes. Lastly, I want to thank
Dr. Charles Luft, for answering my various questions on Python.
"""

import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from scipy import spatial
import open3d as o3d
import os

def load_columns_from_files(file_path, x_column_index, y_column_index, z_column_index, charge_column_index):
    """
    Loads specified columns from a single file into a tuple.

    Args:
        file_path (str): The path to the file.
        x_column_index (int): Index of the X-axis column.
        y_column_index (int): Index of the Y-axis column.
        z_column_index (int): Index of the Z-axis column.
        charge_column_index (int): Index of the charge column.

    Returns:
        tuple: A tuple containing the selected columns (Series).
    """
    try:
        # Load data and select specified columns
        # Assuming files are tab-separated as in your original snippet
        df = pd.read_table(file_path, header=1, sep='\s+', usecols=[x_column_index, y_column_index, z_column_index, charge_column_index])

        # Extract the columns as pandas Series
        x_values = df.iloc[:, 0]
        y_values = df.iloc[:, 1]
        z_values = df.iloc[:, 2]
        charge_values = df.iloc[:, 3]

        return (x_values, y_values, z_values, charge_values)

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None  # Return None or handle error appropriately

def load_all_data_by_filename(folder_path, x_column_index, y_column_index, z_column_index, charge_column_index):
    """
    Loads data from all eligible files in a folder into a dictionary,
    using filenames (without extension) as keys.

    Args:
        folder_path (str): The path to the folder containing the files.
        x_column_index (int): Index of the X-axis column.
        y_column_index (int): Index of the Y-axis column.
        z_column_index (int): Index of the Z-axis column.
        charge_column_index (int): Index of the charge column.

    Returns:
        dict: A dictionary where keys are the filenames (without extension)
              and values are tuples containing the selected columns (Series).
    """
    all_data = {}
    for filename in os.listdir(folder_path):
        # Adjust for your file type if needed (e.g., '.txt')
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            data_tuple = load_columns_from_files(file_path, x_column_index, y_column_index, z_column_index, charge_column_index)

            if data_tuple is not None:  # Check if data was loaded successfully
                # Get the filename without the extension
                filename_without_extension, _ = os.path.splitext(filename)
                all_data[filename_without_extension] = data_tuple

    return all_data

def extract_interior_surface_points_from_dict(data_tuple: tuple, r: float) -> tuple[np.ndarray, list[int]]:
  """Return interior surface points on the point cloud derived from a data tuple.

  Parameters
  ----------
  data_tuple (tuple): A tuple containing the selected columns (Series) from a file.
                        Expected order: (x_values, y_values, z_values, charge_values)
  r (number): The radius of a local neighbourhood

  Return
  ------
  tuple[numpy.ndarray, list[int]]
      A tuple containing:
      - numpy.ndarray: Points on the interior surface of the point cloud.
      - list[int]: Indices of the interior surface points in the original `points` array.
  """
  # Extract the x, y, and z values from the data tuple and convert to a NumPy array
  x_values, y_values, z_values, _ = data_tuple
  points = np.vstack((x_values, y_values, z_values)).T  # Create a NumPy array of shape (n_points, 3)

  # Calculate the mean of the x, y, and z points to use as the internal_point
  internal_point = np.mean(points, axis=0)

  surface_points = []
  point_mask = []
  tree = spatial.KDTree(points)

  for pindx, point in enumerate(points):
    # Step 1: extract a local neighbourhood around the query point
    idx = tree.query_ball_point(point, r, eps=0, p=2)
    nbh = points[idx]

    # Step 2: estimate the normal direction at the query point
    # Add a check for cases where nbh might have too few points
    if len(nbh) < 3:  # Need at least 3 points to form a plane
        continue

    nbh_centered = nbh - np.mean(nbh, axis=0)
    nbh_cov = nbh_centered.T @ nbh_centered
    U, S, _ = np.linalg.svd(nbh_cov)
    n =  U[:, np.argmin(S)]

    # Step 3: Orient the normal inwards
    vector_to_internal_point = internal_point - point
    if np.dot(n, vector_to_internal_point) < 0:
      n = -n

    # Step 4: Search a circular patch in the *inward* normal direction
    center = point + n * r / 2

    ii = tree.query_ball_point(center, r/2, eps=0, p=2)

    # Check if the patch is empty or contains very few points. Adjust threshold as needed.
    # Consider adjusting the threshold (currently 2) based on your data density
    if len(ii) < 2:  # Adjusted condition
        surface_points.append(point)
        point_mask.append(pindx)

  return np.asarray(surface_points), point_mask

def process_and_save_interior_charge_averages(all_data: dict, r: float, output_directory: str, output_filename: str):
  """
  Processes data from the all_data dictionary, calculates the average squared charge
  for each file's interior surface points, and saves the results to a CSV file
  in a specified directory, creating the directory if it doesn't exist.

  Args:
      all_data (dict): A dictionary where keys are filenames (without extension)
                       and values are tuples containing the selected columns (Series).
      r (number): The radius of a local neighbourhood used for surface extraction.
      output_directory (str): The path to the output directory.
      output_filename (str): The name of the output CSV file.
  """
  results = []
  for filename, data_tuple in all_data.items():
    try:
        # Extract interior surface points and their original indices
        surface_points, interior_mask = extract_interior_surface_points_from_dict(data_tuple, r)

        # Get the charge values for the interior surface points
        # Assuming the charge values are the 4th element in the data_tuple (index 3)
        # and are originally aligned with the points
        _, _, _, charge_values = data_tuple
        interior_charges = charge_values[interior_mask]

        # Calculate the average of squared charges
        # Using NumPy's element-wise operation and mean
        average_squared_interior_charge = np.mean(interior_charges**2)

        # Store the filename and the calculated average
        results.append({'Filename': filename, 'Average Squared Interior Charge': average_squared_interior_charge})

    except Exception as e:
        print(f"Error processing {filename}: {e}")
        # Optionally, you could append an entry with the error message to the results

  # Create the output directory if it doesn't exist
  if not os.path.exists(output_directory):
    os.makedirs(output_directory)

  # Construct the full path for the output CSV file
  output_file_path = os.path.join(output_directory, output_filename)

  # Save the results to a CSV file
  if results:  # Only save if there are results to write
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_file_path, index=False)
    print(f"Results saved to {output_file_path}")
  else:
    print("No results to save.")


# Step 1: Load files from directory and process into a dictionary.
folder_with_files =  r'Replace with the actual path' # Replace with the actual path
x_idx, y_idx, z_idx, charge_idx = 0, 1, 2, 3  # Example column indices

all_loaded_data = load_all_data_by_filename(folder_with_files, x_idx, y_idx, z_idx, charge_idx)

# Sub_Step 1: Access data for a specific file to confirm the dataframe looks right in the dictionary. Just change the filename in "" to the desired filename to check.
# if "Desired Filename" in all_loaded_data:
#     x_data, y_data, z_data, charge_data = all_loaded_data["Desired Filename"]
#     print(f"Data for Desired Filename: X={x_data.head()}, Y={y_data.head()}, Z={z_data.head()}, C={charge_data.head()}")

# User Input Section:
r = 0.9  # Adjust the radius as needed
output_directory = r' Specify your desired output directory' # Specify your desired output directory
output_filename = 'Specify your desired output filename'  # Specify your desired output filename

process_and_save_interior_charge_averages(all_loaded_data, r, output_directory, output_filename)


#Check for extract function.
# all_surface_data = {}
# for filename, data_tuple in all_loaded_data.items():
#     try:
#         # Pass the data_tuple and radius directly to the function
#         surface_points, point_mask = extract_interior_surface_points_from_dict(data_tuple, r)
#         all_surface_data[filename] = (surface_points, point_mask)
#     except Exception as e:
#         print(f"Error processing {filename}: {e}")

# Now you can access the extracted surface points and indices
