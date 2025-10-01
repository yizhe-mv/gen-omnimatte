import pandas as pd
from omegaconf import OmegaConf
from flask import Flask, render_template, send_file, jsonify, request
from pathlib import Path
import os

app = Flask(__name__)

class VideoBrowser:
    def __init__(self, dataset_key="0.05", delivery_index="d1", yaml_path="config/dataset.yaml"):
        self.dataset_key = dataset_key
        self.delivery_index = delivery_index
        self.yaml_path = yaml_path
        self.config = OmegaConf.load(yaml_path)
        self.df = None
        self.load_data()
    
    def load_data(self):
        """Load the parquet data for the specified dataset and delivery index."""
        try:
            output_parquet = self.config["troveo_omnimatte_parquet"][self.dataset_key][self.delivery_index]
            self.df = pd.read_parquet(output_parquet)
            print(f"Loaded {len(self.df)} videos from {output_parquet}")
        except Exception as e:
            print(f"Error loading data: {e}")
            self.df = pd.DataFrame()
    
    def get_video_data(self, start_idx=0, num_videos=10):
        """Get a subset of video data for display."""
        if self.df is None or len(self.df) == 0:
            return []
        
        # Only show first 30 videos
        end_idx = min(30, len(self.df))
        videos = []
        
        for idx in range(0, end_idx):
            row = self.df.iloc[idx]
            video_data = {
                'index': idx,
                'text': row.get('text', 'No description'),
                'omni_status': row.get('omni_status', 'unknown'),
                'original_video_path': row.get('path', ''),
                'mask_path': row.get('mask_path', ''),
                'total_time': row.get('total_time', 0),
                'width': row.get('width', 0),
                'height': row.get('height', 0),
                'fps': row.get('fps', 0)
            }
            
            # Get omnimatte video paths
            video_name = Path(row.get('path', '')).stem
            omnimatte_video_root = Path(self.config["troveo_omnimatte_video"][self.dataset_key][self.delivery_index])
            omnimatte_video_folder = omnimatte_video_root / video_name
            
            video_data['omnimatte_videos'] = []
            if omnimatte_video_folder.exists():
                # Get all mp4 files in the omnimatte folder
                for mp4_file in omnimatte_video_folder.glob("*.mp4"):
                    video_data['omnimatte_videos'].append({
                        'name': mp4_file.name,
                        'path': str(mp4_file)
                    })
            
            videos.append(video_data)
        
        return videos
    
    def get_stats(self):
        """Get statistics about the dataset."""
        if self.df is None or len(self.df) == 0:
            return {}
        
        stats = {
            'total_videos': len(self.df),
            'success_count': 0,
            'fail_count': 0,
            'unknown_count': 0
        }
        
        if 'omni_status' in self.df.columns:
            status_counts = self.df['omni_status'].value_counts()
            stats['success_count'] = status_counts.get('success', 0)
            stats['fail_count'] = status_counts.get('fail', 0)
            stats['unknown_count'] = len(self.df) - stats['success_count'] - stats['fail_count']
        
        return stats

# Global browser instance
browser = None

@app.route('/')
def index():
    """Main page showing video list."""
    global browser
    if browser is None:
        return "Error: Browser not initialized", 500
    
    videos = browser.get_video_data()
    stats = browser.get_stats()
    
    return render_template('index.html', 
                         videos=videos, 
                         stats=stats,
                         dataset_key=browser.dataset_key,
                         delivery_index=browser.delivery_index)

@app.route('/video/<int:video_idx>')
def video_detail(video_idx):
    """Detail page for a specific video."""
    global browser
    if browser is None or video_idx >= len(browser.df):
        return "Video not found", 404
    
    row = browser.df.iloc[video_idx]
    video_data = {
        'index': video_idx,
        'text': row.get('text', 'No description'),
        'omni_status': row.get('omni_status', 'unknown'),
        'original_video_path': row.get('path', ''),
        'mask_path': row.get('mask_path', ''),
        'total_time': row.get('total_time', 0),
        'width': row.get('width', 0),
        'height': row.get('height', 0),
        'fps': row.get('fps', 0)
    }
    
    # Get omnimatte video paths
    video_name = Path(row.get('path', '')).stem
    omnimatte_video_root = Path(browser.config["troveo_omnimatte_video"][browser.dataset_key][browser.delivery_index])
    omnimatte_video_folder = omnimatte_video_root / video_name
    
    video_data['omnimatte_videos'] = []
    if omnimatte_video_folder.exists():
        for mp4_file in omnimatte_video_folder.glob("*.mp4"):
            video_data['omnimatte_videos'].append({
                'name': mp4_file.name,
                'path': str(mp4_file)
            })
    
    return render_template('video_detail.html', video=video_data)

@app.route('/serve_video/<path:video_path>')
def serve_video(video_path):
    """Serve video files."""
    try:
        # Handle the path correctly - Flask's path converter removes leading slash
        # but we need to add it back for absolute paths
        if not video_path.startswith('/'):
            video_path = '/' + video_path
        
        if os.path.exists(video_path):
            return send_file(video_path)
        else:
            return f"Video not found: {video_path}", 404
    except Exception as e:
        return f"Error serving video: {e}", 500

@app.route('/api/stats')
def api_stats():
    """API endpoint for statistics."""
    global browser
    if browser is None:
        return jsonify({"error": "Browser not initialized"}), 500
    
    return jsonify(browser.get_stats())

if __name__ == '__main__':
    # Initialize browser with default parameters
    dataset_key = "0.05"
    delivery_index = "d1"
    
    browser = VideoBrowser(dataset_key, delivery_index)
    
    print(f"Starting video browser for dataset {dataset_key}, delivery {delivery_index}")
    print(f"Total videos: {len(browser.df) if browser.df is not None else 0}")
    
    app.run(host='0.0.0.0', port=5001, debug=True)
