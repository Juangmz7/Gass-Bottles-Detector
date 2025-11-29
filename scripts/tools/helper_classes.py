# scripts/tools/helper_classes.py
from datetime import datetime
from typing import List

class GasBottle:
    """
    Represents a single tracked bottle on a single camera.
    """
    def __init__(self, global_id: int, center: tuple, timestamp_in: datetime, cam_id: int, color: str = "N/A"):
        self.global_id = int(global_id)
        self.cx, self.cy = center
        self.timestamp_in = timestamp_in
        self.last_seen = timestamp_in
        self.age = 0
        self.cam_id = int(cam_id)
        
        self.color_history: List[str] = []
        self.color = "N/A"
        if color and color != "N/A":
            self.color_history.append(color)
            self.color = color
            
        self.status = "keep"
        self.pred_prob = 1.0
        
        # === NIEUW: We onthouden ALLE kandidaten (History Tracking) ===
        self.ocr_texts: List[str] = []
        self.year_candidates: List[str] = []
        self.weight_candidates: List[str] = []
        
        # Voor backward compatibility (wordt berekend bij export)
        self.prod_year: str = "N/A"
        self.tarra_weight: str = "N/A"

    def update(self, center: tuple, timestamp: datetime, color: str = "N/A"):
        self.cx, self.cy = center
        self.last_seen = timestamp
        self.age = 0
        if color and color != "N/A":
            self.color_history.append(color)
            self.color = color

    def increment_age(self):
        self.age += 1

    def add_ocr_text(self, text: str):
        if text and text.strip():
            self.ocr_texts.append(text)

    def add_prediction(self, year: str, weight: str):
        """Voegt een nieuwe meting toe aan de historie."""
        if year != "N/A":
            self.year_candidates.append(year)
            # Update de huidige 'laatste' waarde voor live display
            self.prod_year = year 
            
        if weight != "N/A":
            self.weight_candidates.append(weight)
            # Update de huidige 'laatste' waarde voor live display
            self.tarra_weight = weight

    def get_all_detected_colors(self) -> List[str]:
        return list(self.color_history)

    def __repr__(self):
        return f"<GasBottle Cam{self.cam_id}_ID{self.global_id}>"


class GlobalBottle:
    """
    Aggregates GasBottle instances across cameras.
    """
    def __init__(self, initial_bottle: GasBottle):
        self.global_id = initial_bottle.global_id
        self.instances = {}
        self.add_instance(initial_bottle)

    def add_instance(self, bottle: GasBottle):
        if bottle.global_id != self.global_id: return
        if bottle.cam_id not in self.instances:
            self.instances[bottle.cam_id] = bottle
        else:
            existing = self.instances[bottle.cam_id]
            if bottle.last_seen >= existing.last_seen:
                # Merge data before replacing!
                bottle.year_candidates.extend(existing.year_candidates)
                bottle.weight_candidates.extend(existing.weight_candidates)
                self.instances[bottle.cam_id] = bottle

    def get_instance(self, cam_id: int):
        return self.instances.get(cam_id, None)

    def get_all_instances(self):
        return list(self.instances.values())

    def get_dominant_color(self) -> str:
        combined = []
        for inst in self.instances.values():
            combined.extend(inst.get_all_detected_colors())
        if not combined: return "N/A"
        try: return max(set(combined), key=combined.count)
        except: return "N/A"

    def get_aggregated_year_and_weight(self):
        """
        Kiest de beste waarde uit ALLE kandidaten die we OOIT hebben gezien.
        Filtert streng op < 10kg.
        """
        all_years = []
        all_weights = []
        status_list = []
        
        # Verzamel ALLES van alle camera's
        for b in self.instances.values():
            all_years.extend(b.year_candidates)
            all_weights.extend(b.weight_candidates)
            if hasattr(b, 'status'): status_list.append(b.status)

        # 1. JAAR
        final_year = max(set(all_years), key=all_years.count) if all_years else "N/A"
        
        # 2. STATUS
        final_status = "nok" if "nok" in status_list else "ok"

        # 3. GEWICHT (Met strikte filtering)
        final_weight = "N/A"
        
        valid_decimals = []
        valid_integers = []
        
        if all_weights:
            for w_str in all_weights:
                try:
                    val = float(w_str.replace("kg", ""))
                    
                    # === FILTER 1: DE HARDE <10kg REGEL ===
                    # Alles onder de 10kg is netto-inhoud of ruis, dus negeren!
                    if val < 10.0:
                        continue
                        
                    # FILTER 2: Decimaal vs Integer
                    if val % 1 == 0:
                        valid_integers.append(w_str)
                    else:
                        valid_decimals.append(w_str)
                except:
                    continue
            
            # KIES WINNAAR: Decimale getallen > 10kg hebben ALTIJD voorrang
            if valid_decimals:
                final_weight = max(set(valid_decimals), key=valid_decimals.count)
            elif valid_integers:
                # Alleen als fallback pakken we een rond getal
                final_weight = max(set(valid_integers), key=valid_integers.count)

        return final_year, final_weight, final_status

    def get_global_timestamp_in(self) -> datetime:
        insts = self.get_all_instances()
        if not insts: return None
        return min(b.timestamp_in for b in insts)

    def get_global_timestamp_out(self) -> datetime:
        insts = self.get_all_instances()
        if not insts: return None
        return max(b.last_seen for b in insts)

    def is_stale(self, max_age_threshold: int) -> bool:
        if not self.instances: return True
        for b in self.instances.values():
            if b.age < max_age_threshold: return False
        return True

    def get_detected_cams_str(self) -> str:
        cams = sorted(self.instances.keys())
        return ", ".join(str(c) for c in cams)

    def get_global_log_data(self) -> dict:
        ts_in = self.get_global_timestamp_in() or datetime.now()
        ts_out = self.get_global_timestamp_out() or ts_in
        duration = (ts_out - ts_in).total_seconds()
        year, weight, status = self.get_aggregated_year_and_weight()

        return {
            "ObjectID": f"Global_ID_{self.global_id}",
            "Timestamp_in": ts_in.strftime("%Y-%m-%d %H:%M:%S"),
            "Timestamp_out": ts_out.strftime("%Y-%m-%d %H:%M:%S"),
            "Duration": f"{duration:.2f}s",
            "Detected_cams": self.get_detected_cams_str(),
            "Color": self.get_dominant_color(),
            "Prod_Year": year,
            "Tarra_Weight": weight,
            "Status": status
        }