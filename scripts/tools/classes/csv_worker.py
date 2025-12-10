import os
from datetime import datetime
import csv

from config import Config




class CSVLogger:
    def __init__(self, output_dir, model_name):
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
        self.filepath = os.path.join(output_dir, f'M{model_name}_{ts}.csv')
        self.saved_ids = set()
        
        with open(self.filepath, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(Config.CSV_HEADER)

    def save_bottle(self, gb):
        if gb.global_id in self.saved_ids:
            return 
        
        try:
            with open(self.filepath, mode='a', newline='') as f:
                writer = csv.writer(f)
                
                ts_in_obj = gb.get_global_timestamp_in()
                ts_out_obj = gb.get_global_timestamp_out()
                
                t_in = ts_in_obj.strftime("%Y-%m-%d %H:%M:%S") if ts_in_obj else "N/A"
                t_out = ts_out_obj.strftime("%Y-%m-%d %H:%M:%S") if ts_out_obj else "N/A"
                
                duration = "0s"
                if ts_in_obj and ts_out_obj:
                    diff = (ts_out_obj - ts_in_obj).total_seconds()
                    duration = f"{diff:.2f}s"
                
                cams = sorted(gb.instances.keys())
                cams_str = f'"{", ".join(map(str, cams))}"'
                
                color = gb.get_dominant_color()
                status = gb.get_global_status()

                year = getattr(gb, 'year', 'N/A')
                if year == "N/A" or year == None: 
                    year = "?"

                tarra = getattr(gb, 'tarra_weight', 'N/A')
                if tarra == "N/A" or tarra == None: 
                    tarra = "?"

                row = [
                    f"ObjectID{gb.global_id}", t_in, t_out, duration,
                    cams_str, color, year, tarra, status
                ]
                writer.writerow(row)
                
            self.saved_ids.add(gb.global_id)
            print(f"[CSV] Saved Bottle {gb.global_id} Status: {status}")
        except Exception as e:
            print(f"[ERR] Failed to write CSV: {e}")