"""
VİDEODAN HIRSIZ TESPİTİ - GELİŞTİRİLMİŞ VERSİYON
================================================
Track stabilite + Akıllı hız hesabı + Hırsız güven skoru
"""

import cv2
import numpy as np
import json
import time
from pathlib import Path
from collections import defaultdict, deque
from perception.yolo_detector import PerceptionModule
from tracking.tracker import TrackingModule
from config.config import CONFIG


class VideoThiefTester:
    """Geliştirilmiş hırsız tespit sistemi"""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.output_dir = Path("test_results/video_test")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Modüller
        print("\n🔧 Modüller yükleniyor...")
        self.perception = PerceptionModule()
        self.tracking = TrackingModule()
        
        # ✅ TRACK STABİLİTESİ ARTIR
        original_max_lost = CONFIG.MAX_LOST_FRAMES
        CONFIG.MAX_LOST_FRAMES = 90  # 3 saniye (daha uzun track ömrü)
        print(f"✅ MAX_LOST_FRAMES: {original_max_lost} -> {CONFIG.MAX_LOST_FRAMES}")
        
        # Matching mesafesini artır
        self.tracking.max_match_distance = 150.0  # Daha geniş matching
        
        # Video
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Video açılamadı: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(
            str(self.output_dir / "annotated_video.mp4"),
            fourcc, self.fps, (self.width, self.height)
        )
        
        # ✅ TRACK BAŞINA HIZ GEÇMİŞİ (Her track için harici hız tracking)
        self.track_velocities = defaultdict(lambda: deque(maxlen=30))  # Son 30 frame hız
        self.track_positions = defaultdict(lambda: deque(maxlen=10))   # Son 10 pozisyon
        
        # ✅ HIRSIZ GÜVEN SKORU
        self.thief_confidence = defaultdict(float)  # Her track için güven skoru
        
        # Metrikler
        self.metrics = {
            'frames': [],
            'tracks': defaultdict(lambda: {
                'positions': [],
                'velocities': [],
                'frames_seen': 0,
                'avg_velocity': 0,
                'max_velocity': 0,
                'is_thief': False
            }),
            'thief_selections': []
        }
        
        print(f"✅ Video hazır: {self.width}x{self.height} @ {self.fps:.1f}fps")
        print(f"   Toplam frame: {self.total_frames}")
    
    def calculate_velocity_robust(self, track) -> float:
        """
        ÇOK KATMANLI HIZ HESABI
        Birden fazla yöntem kullanarak en güvenilir hızı bul
        """
        track_id = track.id
        
        # ✅ YÖNTEM 1: Harici pozisyon geçmişinden (EN GÜVENİLİR)
        current_pos = np.array(track.center)
        self.track_positions[track_id].append(current_pos)
        
        if len(self.track_positions[track_id]) >= 3:
            positions = list(self.track_positions[track_id])
            
            # Son 5 pozisyondan ortalama hız
            if len(positions) >= 5:
                total_dist = 0
                for i in range(len(positions) - 1):
                    dist = np.linalg.norm(positions[i+1] - positions[i])
                    total_dist += dist
                
                avg_pixel_per_frame = total_dist / (len(positions) - 1)
                pixel_per_sec = avg_pixel_per_frame * self.fps
                
                PIXEL_TO_METER = 0.05
                velocity = pixel_per_sec * PIXEL_TO_METER
                
                # Hız geçmişine ekle
                self.track_velocities[track_id].append(velocity)
                return velocity
            
            # En az 3 pozisyon varsa basit hesap
            else:
                pos1 = positions[-3]
                pos2 = positions[-1]
                
                pixel_dist = np.linalg.norm(pos2 - pos1)
                frames_diff = 2  # 3 pozisyon arası 2 frame
                
                pixel_per_frame = pixel_dist / frames_diff
                pixel_per_sec = pixel_per_frame * self.fps
                
                PIXEL_TO_METER = 0.05
                velocity = pixel_per_sec * PIXEL_TO_METER
                
                self.track_velocities[track_id].append(velocity)
                return velocity
        
        # ✅ YÖNTEM 2: Track'in mean_history'si
        if hasattr(track, 'mean_history') and len(track.mean_history) >= 2:
            history = list(track.mean_history)
            
            if len(history) >= 3:
                pos1 = np.array(history[-3][:2])
                pos2 = np.array(history[-1][:2])
                
                pixel_dist = np.linalg.norm(pos2 - pos1)
                frames_diff = 2
                
                pixel_per_frame = pixel_dist / frames_diff
                pixel_per_sec = pixel_per_frame * self.fps
                
                PIXEL_TO_METER = 0.05
                velocity = pixel_per_sec * PIXEL_TO_METER
                
                self.track_velocities[track_id].append(velocity)
                return velocity
        
        # ✅ YÖNTEM 3: Geçmiş hız ortalaması (fallback)
        if len(self.track_velocities[track_id]) > 0:
            return float(np.mean(list(self.track_velocities[track_id])))
        
        return 0.0
    
    def get_smoothed_velocity(self, track_id: int) -> float:
        """Hız geçmişinden smooth ortalama"""
        if track_id not in self.track_velocities or len(self.track_velocities[track_id]) == 0:
            return 0.0
        
        velocities = list(self.track_velocities[track_id])
        
        # Outlier'ları temizle (medyan filtresi)
        if len(velocities) >= 5:
            median_vel = np.median(velocities)
            filtered = [v for v in velocities if abs(v - median_vel) < median_vel * 0.5]
            if filtered:
                return float(np.mean(filtered))
        
        return float(np.mean(velocities))
    
    def select_thief_with_confidence(self, tracks):
        """
        GÜVEN SKORLU HIRSIZ SEÇİMİ
        Sadece anlık hıza değil, sürekli hızlı olana bak
        """
        if not tracks:
            return None, 0
        
        active_tracks = [t for t in tracks if t.is_active()]
        if not active_tracks:
            return None, 0
        
        # Her track için skor hesapla
        track_scores = {}
        
        for track in active_tracks:
            track_id = track.id
            
            # Anlık hız hesapla
            instant_vel = self.calculate_velocity_robust(track)
            
            # Smooth hız al
            smooth_vel = self.get_smoothed_velocity(track_id)
            
            # Hız geçmişi uzunluğu (track stabilitesi)
            history_length = len(self.track_velocities[track_id])
            
            # ✅ SKOR HESABI
            # - Smooth hız (0-10 puan)
            vel_score = min(smooth_vel * 2, 10)  # 5 m/s = 10 puan
            
            # - History uzunluğu (0-5 puan)
            history_score = min(history_length / 10, 5)  # 10+ frame = 5 puan
            
            # - Anlık hız bonusu (0-3 puan)
            instant_bonus = min(instant_vel, 3)
            
            # Toplam skor
            total_score = vel_score + history_score + instant_bonus
            
            track_scores[track_id] = {
                'score': total_score,
                'smooth_vel': smooth_vel,
                'instant_vel': instant_vel,
                'history': history_length
            }
        
        if not track_scores:
            return None, 0
        
        # En yüksek skorlu track
        best_track_id = max(track_scores.items(), key=lambda x: x[1]['score'])[0]
        best_data = track_scores[best_track_id]
        
        # ✅ MİNİMUM SKOR EŞİĞİ (çok düşük)
        MIN_SCORE = 2.0  # En az 2 puan gerek (çok toleranslı!)
        MIN_VEL = 0.1    # En az 0.1 m/s (0.36 km/h)
        
        if best_data['score'] >= MIN_SCORE and best_data['smooth_vel'] >= MIN_VEL:
            # Güven skorunu artır
            self.thief_confidence[best_track_id] += 0.5
            
            return best_track_id, best_data['smooth_vel']
        
        return None, 0
    
    def draw_annotations(self, frame, tracks, thief_id):
        """Geliştirilmiş görselleştirme"""
        result = frame.copy()
        
        for track in tracks:
            if not track.is_active():
                continue
            
            x1, y1, x2, y2 = track.bbox
            track_id = track.id
            
            # Renk ve kalınlık
            is_thief = (track_id == thief_id)
            color = (0, 0, 255) if is_thief else (0, 255, 0)
            thickness = 3 if is_thief else 2
            
            # Bbox
            cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
            
            # Hız bilgileri
            smooth_vel = self.get_smoothed_velocity(track_id)
            instant_vel = self.calculate_velocity_robust(track)
            
            # Label
            if is_thief:
                label = f"🎯 HIRSIZ #{track_id}"
            else:
                label = f"ID:{track_id}"
            
            label += f" | {smooth_vel:.2f}m/s ({smooth_vel*3.6:.1f}km/h)"
            
            # Debug bilgileri
            hist_len = len(self.track_velocities[track_id])
            pos_len = len(self.track_positions[track_id])
            label += f" [v:{hist_len} p:{pos_len}]"
            
            # Güven skoru (hırsız için)
            if is_thief and track_id in self.thief_confidence:
                conf = self.thief_confidence[track_id]
                label += f" conf:{conf:.1f}"
            
            # Yazı arka planı
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(result, (x1, y1-th-10), (x1+tw, y1), color, -1)
            
            # Yazı
            cv2.putText(result, label, (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
            
            # Trajectory
            if track_id in self.track_positions and len(self.track_positions[track_id]) > 1:
                points = [(int(p[0]), int(p[1])) for p in list(self.track_positions[track_id])]
                for i in range(len(points)-1):
                    cv2.line(result, points[i], points[i+1], color, 2)
        
        return result
    
    def process_video(self):
        """Video işleme"""
        print("\n" + "="*60)
        print("🎬 GELİŞTİRİLMİŞ VİDEO İŞLEME BAŞLIYOR")
        print("="*60)
        
        frame_idx = 0
        start_time = time.time()
        current_thief = None
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame_idx += 1
            timestamp = frame_idx / self.fps
            
            # 1. Detection
            detections = self.perception.detect(frame)
            
            # 2. Tracking
            tracks = self.tracking.update(detections, timestamp)
            
            # 3. Hırsız Seçimi (güven skorlu)
            thief_result = self.select_thief_with_confidence(tracks)
            if thief_result:
                thief_id, thief_vel = thief_result
            else:
                thief_id, thief_vel = None, 0
            
            # 4. Metrikler
            self.metrics['frames'].append({
                'frame': frame_idx,
                'timestamp': timestamp,
                'num_detections': len(detections),
                'num_tracks': len([t for t in tracks if t.is_active()]),
                'thief_id': thief_id,
                'thief_velocity': thief_vel
            })
            
            for track in tracks:
                if track.is_active():
                    tid = track.id
                    vel = self.get_smoothed_velocity(tid)
                    
                    self.metrics['tracks'][tid]['frames_seen'] += 1
                    self.metrics['tracks'][tid]['positions'].append(list(track.center))
                    self.metrics['tracks'][tid]['velocities'].append(vel)
                    self.metrics['tracks'][tid]['max_velocity'] = max(
                        self.metrics['tracks'][tid]['max_velocity'], vel
                    )
                    
                    if tid == thief_id:
                        self.metrics['tracks'][tid]['is_thief'] = True
            
            # Hırsız değişimi
            if thief_id != current_thief and thief_id is not None:
                self.metrics['thief_selections'].append({
                    'frame': frame_idx,
                    'timestamp': timestamp,
                    'thief_id': thief_id,
                    'velocity': thief_vel
                })
                current_thief = thief_id
            
            # 5. Çizim ve kayıt
            annotated = self.draw_annotations(frame, tracks, thief_id)
            self.out.write(annotated)
            
            # İlerleme
            if frame_idx % 30 == 0:
                progress = (frame_idx / self.total_frames) * 100
                elapsed = time.time() - start_time
                fps = frame_idx / elapsed if elapsed > 0 else 0
                
                active_tracks = [t for t in tracks if t.is_active()]
                
                print(f"\n[{frame_idx}/{self.total_frames}] {progress:.1f}% | "
                      f"FPS: {fps:.1f} | Tespit: {len(detections)} | "
                      f"Track: {len(active_tracks)} | Hırsız: {thief_id}")
                
                if active_tracks:
                    print("  Hızlar:")
                    for t in active_tracks[:5]:  # İlk 5 track
                        v = self.get_smoothed_velocity(t.id)
                        h = len(self.track_velocities[t.id])
                        marker = "🎯" if t.id == thief_id else "  "
                        print(f"    {marker} #{t.id}: {v:.2f}m/s ({v*3.6:.1f}km/h) [h:{h}]")
        
        # Cleanup
        self.cap.release()
        self.out.release()
        
        self.calculate_final_metrics()
        self.save_results()
        
        print(f"\n✅ İşlem tamamlandı! ({time.time()-start_time:.1f}s)")
    
    def calculate_final_metrics(self):
        """Final metrikler"""
        for track_id, track_data in self.metrics['tracks'].items():
            if track_data['velocities']:
                track_data['avg_velocity'] = float(np.mean(track_data['velocities']))
        
        total_frames = len(self.metrics['frames'])
        frames_with_detections = sum(1 for f in self.metrics['frames'] if f['num_detections'] > 0)
        frames_with_thief = sum(1 for f in self.metrics['frames'] if f['thief_id'] is not None)
        
        self.metrics['summary'] = {
            'total_frames': total_frames,
            'video_duration_seconds': total_frames / self.fps,
            'fps': self.fps,
            'frames_with_detections': frames_with_detections,
            'detection_rate': frames_with_detections / total_frames if total_frames > 0 else 0,
            'total_unique_tracks': len(self.metrics['tracks']),
            'frames_with_thief': frames_with_thief,
            'thief_detection_rate': frames_with_thief / total_frames if total_frames > 0 else 0,
            'total_thief_changes': len(self.metrics['thief_selections']),
            'unique_thieves': len(set(s['thief_id'] for s in self.metrics['thief_selections']))
        }
    
    def save_results(self):
        """Sonuç kaydet"""
        print("\n" + "="*60)
        print("💾 SONUÇLAR KAYDEDİLİYOR")
        print("="*60)
        
        # JSON
        json_path = self.output_dir / "video_test_metrics.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.metrics, f, indent=2, ensure_ascii=False)
        print(f"✅ JSON: {json_path}")
        
        # Rapor
        report_path = self.output_dir / "video_test_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("GELİŞTİRİLMİŞ HIRSIZ TESPİT SONUÇLARI\n")
            f.write("="*60 + "\n\n")
            
            s = self.metrics['summary']
            
            f.write(f"Toplam Frame: {s['total_frames']}\n")
            f.write(f"Süre: {s['video_duration_seconds']:.1f}s\n")
            f.write(f"Tespit Oranı: {s['detection_rate']*100:.1f}%\n")
            f.write(f"Hırsız Tespit Oranı: {s['thief_detection_rate']*100:.1f}%\n")
            f.write(f"Farklı Track: {s['total_unique_tracks']}\n")
            f.write(f"Farklı Hırsız: {s['unique_thieves']}\n\n")
            
            f.write("TRACK DETAYLARI:\n")
            f.write("-"*60 + "\n")
            for track_id, data in sorted(self.metrics['tracks'].items()):
                f.write(f"\nTrack #{track_id}:\n")
                f.write(f"  Frames: {data['frames_seen']}\n")
                f.write(f"  Avg: {data['avg_velocity']:.3f} m/s ({data['avg_velocity']*3.6:.1f} km/h)\n")
                f.write(f"  Max: {data['max_velocity']:.3f} m/s ({data['max_velocity']*3.6:.1f} km/h)\n")
                if data['is_thief']:
                    f.write(f"  🎯 HIRSIZ!\n")
        
        print(f"✅ Rapor: {report_path}")
        print(f"✅ Video: {self.output_dir / 'annotated_video.mp4'}")
        
        print("\n📊 ÖZET:")
        s = self.metrics['summary']
        print(f"   Hırsız Tespit: {s['thief_detection_rate']*100:.1f}%")
        print(f"   Farklı Hırsız: {s['unique_thieves']}")


def main():
    print("="*60)
    print("GELİŞTİRİLMİŞ HIRSIZ TESPİT SİSTEMİ")
    print("="*60)
    
    video_dir = Path("video")
    if not video_dir.exists():
        print(f"❌ 'video' klasörü bulunamadı!")
        return
    
    video_files = list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.avi"))
    
    if not video_files:
        print(f"❌ Video bulunamadı!")
        return
    
    print(f"\n📁 {len(video_files)} video bulundu:\n")
    for i, vf in enumerate(video_files, 1):
        print(f"   {i}. {vf.name}")
    
    if len(video_files) == 1:
        video_path = str(video_files[0])
        print(f"\n✅ Otomatik seçildi: {video_files[0].name}")
    else:
        choice = input(f"\nSeçim (1-{len(video_files)}): ").strip()
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(video_files):
                video_path = str(video_files[idx])
            else:
                print("❌ Geçersiz!")
                return
        except ValueError:
            print("❌ Geçersiz!")
            return
    
    tester = VideoThiefTester(video_path)
    tester.process_video()
    
    print("\n✅ Tamamlandı!")


if __name__ == "__main__":
    main()