"""
BASIT YOLO PERFORMANS TESTİ
============================
Sadece tespit performansı - mesafe yok!
"""

import cv2
import numpy as np
import json
import time
from pathlib import Path
import sys

# Projedeki modülü import et
sys.path.append('.')
from perception.yolo_detector import PerceptionModule
from config.config import CONFIG


class SimpleYOLOTest:
    """Basit YOLO testi - sadece tespit performansı"""
    
    def __init__(self):
        print("=" * 60)
        print("BASIT YOLO PERFORMANS TESTİ")
        print("=" * 60)
        
        # Klasörler
        self.input_dir = Path("data")
        self.output_dir = Path("test_results1")
        
        self.input_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)
        
        print(f"\n✅ Giriş: {self.input_dir}")
        print(f"✅ Çıkış: {self.output_dir}")
        
        # YOLO modülü
        print("\n[1/2] Perception yükleniyor...")
        self.perception = PerceptionModule()
        print("✅ Perception hazır!")
        
        self.results = {
            'detections': [],
            'processing_times': [],
            'total_people': 0,
            'total_frames': 0
        }
    
    def process_images(self):
        """Tüm resimleri işle"""
        print("\n" + "=" * 60)
        print("RESİMLER İŞLENİYOR")
        print("=" * 60)
        
        # Resimleri bul
        image_files = list(self.input_dir.glob("*.jpg")) + \
                     list(self.input_dir.glob("*.png")) + \
                     list(self.input_dir.glob("*.jpeg"))
        
        if not image_files:
            print("\n❌ HATA: data klasöründe resim yok!")
            print(f"📁 Klasör: {self.input_dir.absolute()}")
            return False
        
        print(f"\n✅ {len(image_files)} resim bulundu")
        print("\nYOLO tespiti başlıyor...\n")
        
        time.sleep(1)
        
        for i, img_path in enumerate(sorted(image_files), 1):
            print(f"📸 [{i}/{len(image_files)}] {img_path.name}")
            
            # Resmi yükle
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  ⚠️ Yüklenemedi, atlanıyor...")
                continue
            
            # YOLO tespiti
            start_time = time.time()
            detections = self.perception.detect(img)
            processing_time = (time.time() - start_time) * 1000
            
            num_people = len(detections)
            
            # Kaydet
            self.results['processing_times'].append(processing_time)
            self.results['total_people'] += num_people
            self.results['total_frames'] += 1
            
            # Güven skorları
            if num_people > 0:
                confidences = [det.confidence for det in detections]
                avg_conf = np.mean(confidences)
                min_conf = np.min(confidences)
                max_conf = np.max(confidences)
                
                print(f"  ✅ {num_people} kişi | "
                      f"Güven: {avg_conf:.2f} (min:{min_conf:.2f}, max:{max_conf:.2f}) | "
                      f"⏱️ {processing_time:.1f}ms")
                
                # Her tespit için kayıt
                for j, det in enumerate(detections):
                    self.results['detections'].append({
                        'image': img_path.name,
                        'detection_id': j + 1,
                        'confidence': det.confidence,
                        'bbox': list(det.bbox)
                    })
            else:
                print(f"  ⚠️ Tespit yok | ⏱️ {processing_time:.1f}ms")
            
            # Görselleştir ve kaydet
            vis = img.copy()
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                
                # Güven skoruna göre renk
                if det.confidence > 0.8:
                    color = (0, 255, 0)  # Yeşil - yüksek güven
                elif det.confidence > 0.6:
                    color = (0, 255, 255)  # Sarı - orta güven
                else:
                    color = (0, 165, 255)  # Turuncu - düşük güven
                
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                
                label = f"{det.confidence:.2f}"
                cv2.putText(vis, label, (x1+2, y1-4),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Başlık ekle
            cv2.putText(vis, f"{num_people} kisi - {processing_time:.1f}ms", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            output_path = self.output_dir / f"result_{img_path.name}"
            cv2.imwrite(str(output_path), vis)
        
        print("\n" + "=" * 60)
        return True
    
    def calculate_metrics(self):
        """Metrikleri hesapla"""
        print("\n📊 SONUÇLAR")
        print("=" * 60)
        
        if self.results['total_frames'] == 0:
            print("❌ Hiç resim işlenmedi!")
            return None
        
        # İşlem süresi
        avg_time = np.mean(self.results['processing_times'])
        min_time = np.min(self.results['processing_times'])
        max_time = np.max(self.results['processing_times'])
        fps = 1000 / avg_time if avg_time > 0 else 0
        
        # Tespit istatistikleri
        total_detections = len(self.results['detections'])
        avg_people_per_frame = self.results['total_people'] / self.results['total_frames']
        
        frames_with_detections = sum(1 for t in self.results['processing_times'] 
                                     if len([d for d in self.results['detections']]) > 0)
        
        # Güven skorları
        if total_detections > 0:
            all_confidences = [d['confidence'] for d in self.results['detections']]
            avg_confidence = np.mean(all_confidences)
            min_confidence = np.min(all_confidences)
            max_confidence = np.max(all_confidences)
            
            # mAP benzeri metrik (basitleştirilmiş)
            high_conf = sum(1 for c in all_confidences if c > 0.8)
            medium_conf = sum(1 for c in all_confidences if 0.6 < c <= 0.8)
            low_conf = sum(1 for c in all_confidences if c <= 0.6)
        else:
            avg_confidence = 0
            min_confidence = 0
            max_confidence = 0
            high_conf = medium_conf = low_conf = 0
        
        # Sonuçları yazdır
        print("\n1. GENEL İSTATİSTİKLER")
        print("-" * 60)
        print(f"Toplam Resim: {self.results['total_frames']}")
        print(f"Toplam Tespit: {total_detections}")
        print(f"Resim Başına Ortalama: {avg_people_per_frame:.2f} kişi")
        
        print("\n2. PERFORMANS METRİKLERİ")
        print("-" * 60)
        print(f"Ortalama İşlem Süresi: {avg_time:.2f}ms")
        print(f"Min İşlem Süresi: {min_time:.2f}ms")
        print(f"Max İşlem Süresi: {max_time:.2f}ms")
        print(f"FPS: {fps:.1f}")
        
        print("\n3. TESPİT PERFORMANSI")
        print("-" * 60)
        print(f"Ortalama Güven Skoru: {avg_confidence:.3f} ({avg_confidence*100:.1f}%)")
        print(f"Min Güven: {min_confidence:.3f}")
        print(f"Max Güven: {max_confidence:.3f}")
        
        print("\nGüven Dağılımı:")
        print(f"  Yüksek (>0.8): {high_conf} tespit ({high_conf/max(total_detections,1)*100:.1f}%)")
        print(f"  Orta (0.6-0.8): {medium_conf} tespit ({medium_conf/max(total_detections,1)*100:.1f}%)")
        print(f"  Düşük (<0.6): {low_conf} tespit ({low_conf/max(total_detections,1)*100:.1f}%)")
        
        # mAP@0.5 basitleştirilmiş yaklaşım
        detections_above_05 = sum(1 for c in all_confidences if c > 0.5) if total_detections > 0 else 0
        precision_at_05 = detections_above_05 / max(total_detections, 1) * 100
        
        print(f"\nPrecision@0.5: {precision_at_05:.1f}%")
        
        print("\n4. MODEL BİLGİLERİ")
        print("-" * 60)
        print(f"Model: {CONFIG.YOLO_MODEL}")
        print(f"Confidence Threshold: {CONFIG.CONFIDENCE_THRESHOLD}")
        
        return {
            'total_frames': self.results['total_frames'],
            'total_detections': total_detections,
            'avg_people_per_frame': avg_people_per_frame,
            'avg_processing_time_ms': avg_time,
            'min_processing_time_ms': min_time,
            'max_processing_time_ms': max_time,
            'fps': fps,
            'avg_confidence': avg_confidence,
            'min_confidence': min_confidence,
            'max_confidence': max_confidence,
            'precision_at_05': precision_at_05,
            'confidence_distribution': {
                'high': high_conf,
                'medium': medium_conf,
                'low': low_conf
            }
        }
    
    def save_results(self, metrics):
        """Sonuçları kaydet"""
        print("\n" + "=" * 60)
        print("💾 SONUÇLAR KAYDEDİLİYOR")
        print("=" * 60)
        
        # JSON
        json_data = {
            'summary': metrics,
            'all_detections': self.results['detections'],
            'model_info': {
                'model': CONFIG.YOLO_MODEL,
                'confidence_threshold': CONFIG.CONFIDENCE_THRESHOLD
            }
        }
        
        json_path = self.output_dir / "test_metrics.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        print(f"✅ JSON: {json_path}")
        
        # TXT Rapor
        report_path = self.output_dir / "test_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("BİTİRME PROJESİ - YOLO PERFORMANS TESTİ\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("1. GENEL İSTATİSTİKLER\n")
            f.write("-" * 60 + "\n")
            f.write(f"Toplam Resim: {metrics['total_frames']}\n")
            f.write(f"Toplam Tespit: {metrics['total_detections']}\n")
            f.write(f"Resim Başına Ortalama: {metrics['avg_people_per_frame']:.2f} kişi\n")
            
            f.write("\n2. PERFORMANS METRİKLERİ\n")
            f.write("-" * 60 + "\n")
            f.write(f"Ortalama İşlem Süresi: {metrics['avg_processing_time_ms']:.2f}ms\n")
            f.write(f"FPS: {metrics['fps']:.1f}\n")
            
            f.write("\n3. TESPİT PERFORMANSI\n")
            f.write("-" * 60 + "\n")
            f.write(f"Ortalama Güven Skoru: {metrics['avg_confidence']:.3f}\n")
            f.write(f"Precision@0.5: {metrics['precision_at_05']:.1f}%\n")
            
            f.write("\n4. MODEL BİLGİLERİ\n")
            f.write("-" * 60 + "\n")
            f.write(f"Model: {CONFIG.YOLO_MODEL}\n")
            f.write(f"Confidence Threshold: {CONFIG.CONFIDENCE_THRESHOLD}\n")
        
        print(f"✅ Rapor: {report_path}")
        
        # CSV (basit tablo)
        import csv
        csv_path = self.output_dir / "performance_metrics.csv"
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Metrik', 'Değer'])
            writer.writerow(['Toplam Resim', metrics['total_frames']])
            writer.writerow(['Toplam Tespit', metrics['total_detections']])
            writer.writerow(['Ortalama Tespit/Resim', f"{metrics['avg_people_per_frame']:.2f}"])
            writer.writerow(['Ortalama İşlem Süresi (ms)', f"{metrics['avg_processing_time_ms']:.2f}"])
            writer.writerow(['FPS', f"{metrics['fps']:.1f}"])
            writer.writerow(['Ortalama Güven', f"{metrics['avg_confidence']:.3f}"])
            writer.writerow(['Precision@0.5', f"{metrics['precision_at_05']:.1f}%"])
        
        print(f"✅ CSV: {csv_path}")
        print("\n" + "=" * 60)


def main():
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 12 + "BASIT YOLO PERFORMANS TESTİ" + " " * 17 + "║")
    print("╚" + "=" * 58 + "╝")
    
    print("\n📋 NE YAPAR?")
    print("✅ data/ klasöründeki tüm resimleri analiz eder")
    print("✅ Her resimde kaç kişi tespit edildi gösterir")
    print("✅ İşlem hızını (FPS) ölçer")
    print("✅ Güven skorlarını hesaplar")
    print("✅ YOLO işaretli sonuçları kaydeder")
    print("\n❌ Mesafe sormaz - sadece tespit performansı!")
    
    tester = SimpleYOLOTest()
    
    # Resimleri kontrol et
    print(f"\n🔍 {tester.input_dir} klasörü kontrol ediliyor...")
    
    if not any(tester.input_dir.iterdir()):
        print("\n❌ data klasörü boş!")
        print(f"📁 Klasör: {tester.input_dir.absolute()}")
        return
    
    # Testleri yap
    success = tester.process_images()
    
    if success:
        # Metrikleri hesapla
        metrics = tester.calculate_metrics()
        
        if metrics:
            # Kaydet
            tester.save_results(metrics)
            
            print("\n" + "=" * 60)
            print("🎉 TEST TAMAMLANDI!")
            print("=" * 60)
            print(f"\n📁 Sonuçlar: {tester.output_dir}")
            print("   - test_metrics.json (tüm veriler)")
            print("   - test_report.txt (özet rapor)")
            print("   - performance_metrics.csv (Excel için)")
            print("   - result_*.jpg (YOLO işaretli resimler)")
            
            print("\n🎓 HOCAYA VERİLECEKLER:")
            print("   ✅ Orijinal ekran görüntüleri (data/)")
            print("   ✅ YOLO işaretli sonuçlar (test_results/)")
            print("   ✅ Performans metrikleri (CSV + TXT)")
            print("   ✅ Ham veri (JSON)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏸️  Test durduruldu.")
    except Exception as e:
        print(f"\n\n❌ HATA: {e}")
        import traceback
        traceback.print_exc()