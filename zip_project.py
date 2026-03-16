import zipfile
import os

def zip_project(source_dir, output_filename):
    with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(source_dir):
            # Exclude unwanted directories
            dirs[:] = [d for d in dirs if d not in ['.git', '__pycache__', 'venv', 'env', '.idea', '.vscode']]
            
            for file in files:
                if file == output_filename or file.endswith('.pyc'):
                    continue
                    
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, start=source_dir)
                zipf.write(file_path, arcname)
                
    print(f"Project successfully zipped to: {output_filename}")

if __name__ == "__main__":
    # Zip the current directory
    zip_project('.', 'Mosquito_Wingbeat_Project_Complete.zip')
