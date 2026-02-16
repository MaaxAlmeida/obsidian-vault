
#!/usr/bin/env python3  
"""  
PTZ Camera Control with AI Person Detection - Advanced Multi-Camera System  
Features: Auto-tracking, Smart Patrol, Multi-camera Support, Preset Management  
"""  
  
import cv2  
import tkinter as tk  
from tkinter import ttk, messagebox, simpledialog  
from PIL import Image, ImageTk  
import threading  
import time  
import queue  
import json  
import os  
from datetime import datetime, timedelta  
from pathlib import Path  
from onvif import ONVIFCamera  
import numpy as np  
from collections import deque  
  
# Check for AI dependencies  
try:  
    import torch  
    from ultralytics import YOLO  
  
    AI_AVAILABLE = True  
except ImportError:  
    AI_AVAILABLE = False  
    print("⚠️ AI not available. Install: pip install torch ultralytics")  
  
  
class PIDController:  
    """PID Controller for smooth camera tracking"""  
    def __init__(self, Kp=1.0, Ki=0.0, Kd=0.0):  
        self.Kp = Kp  # Proportional gain  
        self.Ki = Ki  # Integral gain  
        self.Kd = Kd  # Derivative gain  
  
        self.last_error = 0.0  
        self.integral = 0.0  
        self.last_time = time.time()  
  
    def compute(self, error):  
        """Compute PID output"""  
        current_time = time.time()  
        dt = current_time - self.last_time  
  
        if dt <= 0.0:  
            dt = 0.01  
  
        # Proportional term  
        P = self.Kp * error  
  
        # Integral term (with anti-windup)  
        self.integral += error * dt  
        self.integral = max(-1.0, min(1.0, self.integral))  # Clamp  
        I = self.Ki * self.integral  
  
        # Derivative term  
        derivative = (error - self.last_error) / dt  
        D = self.Kd * derivative  
  
        # PID output  
        output = P + I + D  
  
        # Update state  
        self.last_error = error  
        self.last_time = current_time  
  
        return output  
  
    def reset(self):  
        """Reset PID controller"""  
        self.last_error = 0.0  
        self.integral = 0.0  
        self.last_time = time.time()  
  
  
class KalmanFilter:  
    """Simple Kalman Filter for position tracking and prediction"""  
    def __init__(self):  
        # State: [x, y, vx, vy] - position and velocity  
        self.state = np.array([0.0, 0.0, 0.0, 0.0])  
  
        # Covariance matrix  
        self.P = np.eye(4) * 1000  # High initial uncertainty  
  
        # Process noise (how much we trust the model)        self.Q = np.eye(4) * 0.01  
  
        # Measurement noise (how much we trust measurements)  
        self.R = np.eye(2) * 10  
  
        self.last_time = time.time()  
  
    def predict(self, dt):  
        """Predict next state based on constant velocity model"""  
        # State transition matrix (constant velocity)  
        F = np.array([  
            [1, 0, dt, 0],  
            [0, 1, 0, dt],  
            [0, 0, 1, 0],  
            [0, 0, 0, 1]  
        ])  
  
        # Predict state  
        self.state = F @ self.state  
  
        # Predict covariance  
        self.P = F @ self.P @ F.T + self.Q  
  
        return self.state[:2]  # Return position  
  
    def update(self, measurement):  
        """Update state with new measurement"""  
        # Measurement matrix (we only measure position)  
        H = np.array([  
            [1, 0, 0, 0],  
            [0, 1, 0, 0]  
        ])  
  
        # Innovation (measurement residual)  
        y = measurement - H @ self.state  
  
        # Innovation covariance  
        S = H @ self.P @ H.T + self.R  
  
        # Kalman gain  
        K = self.P @ H.T @ np.linalg.inv(S)  
  
        # Update state  
        self.state = self.state + K @ y  
  
        # Update covariance  
        I = np.eye(4)  
        self.P = (I - K @ H) @ self.P  
  
        return self.state[:2]  # Return filtered position  
  
    def get_velocity(self):  
        """Get current velocity estimate"""  
        return self.state[2], self.state[3]  
  
    def reset(self):  
        """Reset filter"""  
        self.state = np.array([0.0, 0.0, 0.0, 0.0])  
        self.P = np.eye(4) * 1000  
        self.last_time = time.time()  
  
  
class CameraController:  
    """Individual camera controller with auto-tracking"""  
  
    def __init__(self, camera_id, rtsp_url, camera_ip, camera_port, username, password, parent_system=None):  
        self.camera_id = camera_id  
        self.rtsp_url = rtsp_url  
        self.camera_ip = camera_ip  
        self.camera_port = camera_port  
        self.username = username  
        self.password = password  
        self.parent_system = parent_system  # Reference to MultiCameraSystem for accessing UI vars  
  
        # Video capture        self.cap = None  
        self.is_playing = False  
        self.current_frame = None  
        self.frame_queue = queue.Queue(maxsize=2)  
  
        # PTZ  
        self.onvif_camera = None  
        self.ptz_service = None  
        self.media_service = None  
        self.profile_token = None  
        self.manual_position = {'pan': 0.0, 'tilt': 0.0, 'zoom': 0.0}  
        self.use_manual_tracking = False  
  
        # Auto-tracking PROFISSIONAL  
        self.tracking_enabled = False  
        self.tracking_active = False  
        self.tracking_target = None  
        self.tracking_return_preset = None  
        self.tracking_return_delay = 5  # seconds  
        self.tracking_last_seen = None  
  
        # NOVO: Sistema de tracking PROFISSIONAL com predição  
        self.tracking_min_interval = 0.25  # 250ms entre comandos (cooldown agressivo)  
        self.tracking_last_command = 0  
        self.tracking_position_history = deque(maxlen=10)  # Histórico maior para predição  
        self.tracking_moving = False  
        self.tracking_move_lock = threading.Lock()  
  
        # Dead zone (zona morta - não move se próximo ao centro)  
        self.tracking_dead_zone = 0.10  # 10% do centro (padrão)  
  
        # NOVO: Predição de movimento        self.tracking_velocity_x = 0.0  # Velocidade da pessoa em X  
        self.tracking_velocity_y = 0.0  # Velocidade da pessoa em Y  
        self.tracking_last_target_pos = None  # Última posição conhecida  
        self.tracking_last_target_time = None  # Tempo da última posição  
  
        # NOVO: Controle de aproximação        self.tracking_last_distance = None  # Última distância  
        self.tracking_improving = False  # Está melhorando?  
        self.tracking_command_pending = False  # Comando aguardando execução  
  
        # NOVO: Controle de estabilidade (evita oscilação)        self.tracking_stability_zone = 0.08  # 8% - zona de estabilidade (menor que dead zone)  
        self.tracking_stable_frames = 0  # Contador de frames estáveis  
        self.tracking_stability_required = 5  # Frames necessários para considerar estável  
        self.tracking_is_stable = False  # Flag de estabilidade  
        self.tracking_reactivation_threshold = 0.15  # 15% - reativa se distância aumentar muito  
  
        # NOVO: Zona de Precisão (movimentos ultra-suaves quando muito perto)        self.tracking_precision_zone = 0.15  # 15% - zona de precisão  
        self.tracking_in_precision_mode = False  # Flag de modo precisão  
        self.tracking_precision_interval = 0.5  # 500ms entre comandos quando em precisão (2x mais lento)  
  
        # NOVO: Detecção de velocidade de movimento do objeto        self.tracking_last_bbox_center = None  # Última posição do centro da bbox  
        self.tracking_last_bbox_time = None    # Tempo da última posição  
        self.tracking_object_velocity = 0.0    # Velocidade do objeto (pixels/segundo)  
        self.tracking_speed_mode = "auto"      # Modos: "auto", "slow", "medium", "fast"  
  
        # PID Controllers SIMPLIFICADOS (apenas Proporcional + leve Derivativo)        self.pid_pan = PIDController(Kp=2.5, Ki=0.0, Kd=0.5)  
        self.pid_tilt = PIDController(Kp=2.5, Ki=0.0, Kd=0.5)  
  
        # DEBUG RECORDER (para análise de tracking)  
        from tracking_debug_recorder import TrackingDebugRecorder  
        self.debug_recorder = TrackingDebugRecorder(output_dir=f"tracking_debug/camera_{camera_id}")  
        self.debug_recording = False  
  
        # Patrol  
        self.patrol_active = False  
        self.patrol_current_index = 0  
        self.patrol_selected_presets = []  
        self.patrol_paused_for_tracking = False  
  
        # Initialize ONVIF  
        self.init_onvif()  
  
    def init_onvif(self):  
        """Initialize ONVIF connection"""  
        try:  
            self.onvif_camera = ONVIFCamera(self.camera_ip, self.camera_port,  
                                            self.username, self.password)  
            self.ptz_service = self.onvif_camera.create_ptz_service()  
            self.media_service = self.onvif_camera.create_media_service()  
            profiles = self.media_service.GetProfiles()  
            self.profile_token = profiles[0].token  
  
            # Check position tracking  
            try:  
                status_req = self.ptz_service.create_type('GetStatus')  
                status_req.ProfileToken = self.profile_token  
                status = self.ptz_service.GetStatus(status_req)  
                if status.Position.PanTilt.x == 0.0 and status.Position.PanTilt.y == 0.0:  
                    self.use_manual_tracking = True  
            except:  
                self.use_manual_tracking = True  
  
            print(f"✅ Camera {self.camera_id} ONVIF initialized")  
        except Exception as e:  
            print(f"❌ Camera {self.camera_id} ONVIF error: {e}")  
  
    def start_capture(self):  
        """Start video capture"""  
        try:  
            if self.cap is None or not self.cap.isOpened():  
                self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)  
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  
  
            self.is_playing = True  
            threading.Thread(target=self._capture_loop, daemon=True).start()  
            return True  
        except Exception as e:  
            print(f"Capture error camera {self.camera_id}: {e}")  
            return False  
  
    def stop_capture(self):  
        """Stop video capture"""  
        self.is_playing = False  
        if self.cap:  
            self.cap.release()  
            self.cap = None  
  
    def _capture_loop(self):  
        """Capture frames loop"""  
        while self.is_playing:  
            ret, frame = self.cap.read()  
            if ret:  
                self.current_frame = frame  
                try:  
                    self.frame_queue.put_nowait(frame)  
                except queue.Full:  
                    pass  
  
    def get_frame(self):  
        """Get latest frame"""  
        try:  
            return self.frame_queue.get_nowait()  
        except queue.Empty:  
            return None  
  
    def ptz_move(self, direction, speed=0.5):  
        """Move PTZ camera"""  
        try:  
            if not self.ptz_service or not self.profile_token:  
                return  
  
            request = self.ptz_service.create_type('ContinuousMove')  
            request.ProfileToken = self.profile_token  
  
            pan, tilt = 0.0, 0.0  
            if direction == "up":  
                tilt = speed  
            elif direction == "down":  
                tilt = -speed  
            elif direction == "left":  
                pan = -speed  # CORRIGIDO: esquerda = pan negativo  
            elif direction == "right":  
                pan = speed   # CORRIGIDO: direita = pan positivo  
  
            request.Velocity = {  
                'PanTilt': {'x': pan, 'y': tilt},  
                'Zoom': {'x': 0.0}  
            }  
  
            self.ptz_service.ContinuousMove(request)  
  
            if self.use_manual_tracking:  
                movement = speed * 0.5  
                if direction == "up":  
                    self.manual_position['tilt'] += movement  
                elif direction == "down":  
                    self.manual_position['tilt'] -= movement  
                elif direction == "left":  
                    self.manual_position['pan'] -= movement  # CORRIGIDO: esquerda = decrementa  
                elif direction == "right":  
                    self.manual_position['pan'] += movement  # CORRIGIDO: direita = incrementa  
  
                self.manual_position['pan'] = max(-1.0, min(1.0, self.manual_position['pan']))  
                self.manual_position['tilt'] = max(-1.0, min(1.0, self.manual_position['tilt']))  
        except Exception as e:  
            print(f"Move error: {e}")  
  
    def ptz_stop(self):  
        """Stop PTZ movement"""  
        try:  
            if self.ptz_service and self.profile_token:  
                request = self.ptz_service.create_type('Stop')  
                request.ProfileToken = self.profile_token  
                request.PanTilt = True  
                request.Zoom = True  
                self.ptz_service.Stop(request)  
        except:  
            pass  
  
    def ptz_zoom(self, direction, speed=0.5):  
        """Zoom PTZ camera"""  
        try:  
            if not self.ptz_service or not self.profile_token:  
                return  
  
            request = self.ptz_service.create_type('ContinuousMove')  
            request.ProfileToken = self.profile_token  
  
            zoom = speed if direction == "in" else -speed  
            request.Velocity = {  
                'PanTilt': {'x': 0.0, 'y': 0.0},  
                'Zoom': {'x': zoom}  
            }  
  
            self.ptz_service.ContinuousMove(request)  
  
            if self.use_manual_tracking:  
                zoom_amount = speed * 0.5  
                if direction == "in":  
                    self.manual_position['zoom'] += zoom_amount  
                else:  
                    self.manual_position['zoom'] -= zoom_amount  
                self.manual_position['zoom'] = max(0.0, min(1.0, self.manual_position['zoom']))  
        except:  
            pass  
  
    def goto_preset(self, position):  
        """Go to preset position"""  
        try:  
            if 'native_token' in position:  
                try:  
                    goto_request = self.ptz_service.create_type('GotoPreset')  
                    goto_request.ProfileToken = self.profile_token  
                    goto_request.PresetToken = position['native_token']  
                    goto_request.Speed = {'PanTilt': {'x': 0.5, 'y': 0.5}, 'Zoom': {'x': 0.5}}  
                    self.ptz_service.GotoPreset(goto_request)  
                    self.manual_position = position.copy()  
                    return True  
                except:  
                    pass  
            return False        except:  
            return False  
  
    def start_auto_tracking(self, detection_bbox, frame_shape):  
        """  
        Auto-tracking OTIMIZADO - Versão Profissional Simplificada  
        Mudanças:        - Movimento diagonal otimizado (pan+tilt simultâneos)        - Intervalo mínimo entre comandos (evita spam)        - Dead zone inteligente        - Comandos únicos (não fica enviando vários)        """        if not self.tracking_enabled or not self.ptz_service:  
            return  
  
        # Salvar posição de retorno (primeira vez)  
        if not self.tracking_active:  
            self.tracking_return_preset = self.manual_position.copy()  
            if self.patrol_active:  
                self.patrol_paused_for_tracking = True  
            print(f"🎯 Camera {self.camera_id} started OPTIMIZED tracking")  
  
        self.tracking_active = True  
        self.tracking_target = detection_bbox  
        self.tracking_last_seen = time.time()  
  
        # ===== CÁLCULO DE POSIÇÕES =====  
        x1, y1, x2, y2 = detection_bbox  
        bbox_center_x = (x1 + x2) / 2.0  
        bbox_center_y = (y1 + y2) / 2.0  
        frame_h, frame_w = frame_shape[:2]  
        center_x = frame_w / 2.0  
        center_y = frame_h / 2.0  
  
        # ===== DETECÇÃO DE VELOCIDADE DO OBJETO =====  
        current_time = time.time()  
        object_velocity = 0.0  
  
        if self.tracking_last_bbox_center is not None and self.tracking_last_bbox_time is not None:  
            # Calcular distância percorrida (em pixels)  
            last_x, last_y = self.tracking_last_bbox_center  
            dx = bbox_center_x - last_x  
            dy = bbox_center_y - last_y  
            distance_moved = np.sqrt(dx**2 + dy**2)  
  
            # Calcular tempo decorrido  
            time_elapsed = current_time - self.tracking_last_bbox_time  
  
            if time_elapsed > 0:  
                # Velocidade em pixels/segundo  
                object_velocity = distance_moved / time_elapsed  
  
                # Suavizar com média móvel (80% anterior + 20% atual)  
                self.tracking_object_velocity = (self.tracking_object_velocity * 0.8) + (object_velocity * 0.2)  
  
        # Atualizar histórico  
        self.tracking_last_bbox_center = (bbox_center_x, bbox_center_y)  
        self.tracking_last_bbox_time = current_time  
  
        # Classificar velocidade do objeto  
        if self.tracking_object_velocity < 20:  
            object_speed_class = "PARADO/LENTO"  
        elif self.tracking_object_velocity < 80:  
            object_speed_class = "MÉDIO"  
        elif self.tracking_object_velocity < 200:  
            object_speed_class = "RÁPIDO"  
        else:  
            object_speed_class = "MUITO RÁPIDO"  
  
        # Erros normalizados (-1 a +1)  
        error_x = (bbox_center_x - center_x) / (frame_w / 2.0)  
        error_y = (bbox_center_y - center_y) / (frame_h / 2.0)  
        distance = np.sqrt(error_x**2 + error_y**2)  
  
        # ===== ZONA DE PARADA - LER DA UI DINAMICAMENTE! =====  
        # Pegar valor da UI se disponível, senão usar padrão        STOP_ZONE = 0.20  # Valor padrão  
        if self.parent_system and hasattr(self.parent_system, 'stop_zone_var'):  
            STOP_ZONE = self.parent_system.stop_zone_var.get()  
  
        if distance < STOP_ZONE:  
            print(f"🛑 ZONA DE PARADA! dist={distance:.3f} < {STOP_ZONE:.2f} ({int(STOP_ZONE*100)}%) - Movimentos PAUSADOS")  
            print(f"   (Pessoa muito próxima do centro - câmera estabilizada)")  
            return  
  
        # ===== COOLDOWN NORMAL =====  
        now = time.time()  
        time_since_last = now - self.tracking_last_command  
  
        if time_since_last < self.tracking_min_interval:  
            remaining = self.tracking_min_interval - time_since_last  
            print(f"⏸️ COOLDOWN: aguardando {remaining*1000:.0f}ms")  
            return  
  
        # Verificar se já há comando em execução (LOCK)  
        if self.tracking_moving or not self.tracking_move_lock.acquire(blocking=False):  
            print(f"🔒 LOCKED: comando anterior executando")  
            return  
        else:  
            self.tracking_move_lock.release()  
            print(f"✅ READY: dist={distance:.3f} erro_x={error_x:+.2f} erro_y={error_y:+.2f}")  
  
        # ===== ANÁLISE POR EIXO INDEPENDENTE - LER DA UI DINAMICAMENTE! =====  
        # Tolerância para cada eixo (zona morta por eixo)        AXIS_TOLERANCE = 0.12  # Valor padrão  
        if self.parent_system and hasattr(self.parent_system, 'axis_tolerance_var'):  
            AXIS_TOLERANCE = self.parent_system.axis_tolerance_var.get()  
  
        # Determinar se precisa mover em cada eixo  
        need_move_x = abs(error_x) > AXIS_TOLERANCE  
        need_move_y = abs(error_y) > AXIS_TOLERANCE  
  
        # Se não precisa mover em nenhum eixo, já está centralizado!  
        if not need_move_x and not need_move_y:  
            print(f"✅ CENTRALIZADO! erro_x={error_x:+.3f} erro_y={error_y:+.3f} (dentro da tolerância ±{AXIS_TOLERANCE:.0%})")  
            return  
  
        # ===== APROXIMAÇÃO SUAVE POR EIXO =====  
        # Calcular velocidade PROPORCIONAL ao erro em cada eixo        # Quanto maior o erro, mais rápido (mas com limite)  
        pan_speed = 0.0  
        tilt_speed = 0.0  
  
            # ===== DETERMINAR MULTIPLICADOR DE VELOCIDADE - LER DA UI! =====  
        # Baseado no modo selecionado e velocidade do objeto  
        if self.tracking_speed_mode == "auto":  
            # MODO AUTOMÁTICO: Ajusta baseado na velocidade do objeto  
            # Pegar thresholds da UI se disponível            thresh_slow = 20  
            thresh_medium = 80  
            thresh_fast = 200  
            mult_slow = 0.8  
            mult_medium = 1.2  
            mult_fast = 1.8  
            mult_turbo = 2.5  
  
            if self.parent_system:  
                if hasattr(self.parent_system, 'thresh_slow_var'):  
                    thresh_slow = self.parent_system.thresh_slow_var.get()  
                if hasattr(self.parent_system, 'thresh_medium_var'):  
                    thresh_medium = self.parent_system.thresh_medium_var.get()  
                if hasattr(self.parent_system, 'thresh_fast_var'):  
                    thresh_fast = self.parent_system.thresh_fast_var.get()  
                if hasattr(self.parent_system, 'auto_slow_mult_var'):  
                    mult_slow = self.parent_system.auto_slow_mult_var.get()  
                if hasattr(self.parent_system, 'auto_medium_mult_var'):  
                    mult_medium = self.parent_system.auto_medium_mult_var.get()  
                if hasattr(self.parent_system, 'auto_fast_mult_var'):  
                    mult_fast = self.parent_system.auto_fast_mult_var.get()  
                if hasattr(self.parent_system, 'auto_turbo_mult_var'):  
                    mult_turbo = self.parent_system.auto_turbo_mult_var.get()  
  
            if self.tracking_object_velocity < thresh_slow:  
                # Objeto parado/lento  
                speed_multiplier = mult_slow  
                mode_label = f"AUTO-LENTO ({mult_slow:.1f}x)"  
            elif self.tracking_object_velocity < thresh_medium:  
                # Objeto velocidade média  
                speed_multiplier = mult_medium  
                mode_label = f"AUTO-MÉDIO ({mult_medium:.1f}x)"  
            elif self.tracking_object_velocity < thresh_fast:  
                # Objeto rápido  
                speed_multiplier = mult_fast  
                mode_label = f"AUTO-RÁPIDO ({mult_fast:.1f}x)"  
            else:  
                # Objeto muito rápido - máximo boost  
                speed_multiplier = mult_turbo  
                mode_label = f"AUTO-TURBO ({mult_turbo:.1f}x)"  
        elif self.tracking_speed_mode == "slow":  
            speed_multiplier = 0.6  
            mode_label = "LENTO"  
        elif self.tracking_speed_mode == "medium":  
            speed_multiplier = 1.0  
            mode_label = "MÉDIO"  
        elif self.tracking_speed_mode == "fast":  
            speed_multiplier = 1.5  
            mode_label = "RÁPIDO"  
        else:  
            speed_multiplier = 1.0  
            mode_label = "PADRÃO"  
  
        # EIXO X (Horizontal - Pan)  
        if need_move_x:  
            # Velocidade base dependendo da distância  
            if distance < 0.40:  # Próximo ao alvo  
                speed_x = abs(error_x) * 0.15  
                speed_x = min(0.05, speed_x)  
                speed_x = max(0.02, speed_x)  
            else:  
                speed_x = abs(error_x) * 0.3  
                speed_x = min(0.12, speed_x)  
                speed_x = max(0.03, speed_x)  
  
            # APLICAR MULTIPLICADOR DE VELOCIDADE  
            speed_x = speed_x * speed_multiplier  
  
            # Limitar após multiplicação  
            speed_x = min(0.25, speed_x)  # Máximo absoluto 25%  
  
            # CORREÇÃO DEFINITIVA: INVERTE porque sua câmera usa mapeamento específico            pan_speed = -error_x * speed_x / abs(error_x)  
  
            print(f"   📍 PAN: erro={error_x:+.3f} → speed={pan_speed:+.3f} (modo={mode_label})")  
  
        # EIXO Y (Vertical - Tilt)  
        if need_move_y:  
            # Velocidade base dependendo da distância  
            if distance < 0.40:  # Próximo ao alvo  
                speed_y = abs(error_y) * 0.15  
                speed_y = min(0.05, speed_y)  
                speed_y = max(0.02, speed_y)  
            else:  
                speed_y = abs(error_y) * 0.3  
                speed_y = min(0.12, speed_y)  
                speed_y = max(0.03, speed_y)  
  
            # APLICAR MULTIPLICADOR DE VELOCIDADE  
            speed_y = speed_y * speed_multiplier  
  
            # Limitar após multiplicação  
            speed_y = min(0.25, speed_y)  # Máximo absoluto 25%  
  
            # Inverte tilt (baixo = negativo)            tilt_speed = -error_y * speed_y / abs(error_y)  
  
            print(f"   📍 TILT: erro={error_y:+.3f} → speed={tilt_speed:+.3f} (modo={mode_label})")  
  
        # ===== ENVIAR COMANDO =====  
        print(f"🎯 Movendo [{mode_label}]: obj_vel={self.tracking_object_velocity:.1f}px/s ({object_speed_class})")  
        print(f"   dist={distance:.3f} pan={pan_speed:+.3f} tilt={tilt_speed:+.3f} mult={speed_multiplier:.1f}x")  
  
        # Enviar comando (EM THREAD para não bloquear)  
        threading.Thread(target=self._execute_optimized_tracking_move,  
                        args=(pan_speed, tilt_speed),  
                        daemon=True).start()  
  
        self.tracking_last_command = now  
  
    def _execute_optimized_tracking_move(self, pan_speed, tilt_speed):  
        """Executa movimento otimizado - UM COMANDO POR VEZ"""  
        # Lock para evitar comandos simultâneos  
        if not self.tracking_move_lock.acquire(blocking=False):  
            return  # Já está movendo  
  
        try:  
            # Enviar comando ContinuousMove (PAN + TILT SIMULTÂNEOS = DIAGONAL!)  
            request = self.ptz_service.create_type('ContinuousMove')  
            request.ProfileToken = self.profile_token  
            request.Velocity = {  
                'PanTilt': {'x': pan_speed, 'y': tilt_speed},  
                'Zoom': {'x': 0.0}  
            }  
  
            self.ptz_service.ContinuousMove(request)  
            self.tracking_moving = True  
  
            # Auto-stop após 100ms (RÁPIDO - comandos curtos!)  
            threading.Timer(0.10, self._auto_stop_tracking).start()  
  
            # Aguardar para não soltar lock imediatamente  
            time.sleep(0.11)  
  
        except Exception as e:  
            print(f"❌ Tracking move error: {e}")  
        finally:  
            self.tracking_move_lock.release()  
  
    def _auto_stop_tracking(self):  
        """Para movimento automaticamente"""  
        if self.tracking_moving:  
            try:  
                stop_req = self.ptz_service.create_type('Stop')  
                stop_req.ProfileToken = self.profile_token  
                stop_req.PanTilt = True  
                stop_req.Zoom = True  
                self.ptz_service.Stop(stop_req)  
                self.tracking_moving = False  
                print(f"⏹️ STOP: movimento finalizado (100ms)")  
            except Exception as e:  
                self.tracking_moving = False  # Resetar mesmo com erro  
                print(f"⚠️ STOP error: {e}")  
  
    def _execute_pid_tracking_move(self, error_x, error_y, distance, boost_label):  
        """Execute PTZ movement using PID controllers - SMOOTH and PRECISE"""  
  
        # Use lock to prevent simultaneous commands  
        if not self.tracking_move_lock.acquire(blocking=False):  
            print(f"⏭ Skipping PID move (already moving)")  
            return  
  
        try:  
            # ============ LÓGICA CORRETA (CALIBRADO) ============  
            # Baseado em calibração real com tracking_direction_simulator.py            #            # DESCOBERTA DA CALIBRAÇÃO:            # error_x NEGATIVO (esquerda) → comando LEFT  (pan NEGATIVO)            # error_x POSITIVO (direita)  → comando RIGHT (pan POSITIVO)            # error_y NEGATIVO (acima)    → comando UP    (tilt POSITIVO)            # error_y POSITIVO (abaixo)   → comando DOWN  (tilt NEGATIVO)            #            # Portanto:            # - Pan: DIRETO (error_x → pan speed)            # - Tilt: INVERTIDO (error_y negativo = tilt positivo)  
            # Compute PID output            pan_output = self.pid_pan.compute(error_x)  # DIRETO: erro esquerdo = pan negativo  
            tilt_output = self.pid_tilt.compute(error_y)  # Para inverter depois  
  
            # Aplicar velocidades COM INVERSÃO DO TILT            pan_speed = max(-1.0, min(1.0, pan_output))  # DIRETO: erro → velocidade  
            tilt_speed = max(-1.0, min(1.0, -tilt_output))  # INVERTIDO: erro negativo = tilt positivo  
  
            # Validação automática            person_pos = ""  
            expected = ""  
            actual = ""  
            status = "✅"  
  
            if error_x < -0.05:  
                person_pos = "Pessoa ←ESQUERDA"  
                expected = "deve mover ←ESQUERDA (pan<0)"  
                if pan_speed < 0:  
                    actual = f"movendo ←ESQUERDA (pan={pan_speed:+.2f})"  
                else:  
                    actual = f"⚠️ ERRO! movendo →DIREITA (pan={pan_speed:+.2f})"  
                    status = "❌"  
            elif error_x > 0.05:  
                person_pos = "Pessoa →DIREITA"  
                expected = "deve mover →DIREITA (pan>0)"  
                if pan_speed > 0:  
                    actual = f"movendo →DIREITA (pan={pan_speed:+.2f})"  
                else:  
                    actual = f"⚠️ ERRO! movendo ←ESQUERDA (pan={pan_speed:+.2f})"  
                    status = "❌"  
            else:  
                person_pos = "Pessoa ●CENTRO-X"  
                expected = "pan ok"  
                actual = f"pan={pan_speed:+.2f}"  
  
            if error_y < -0.05:  
                person_pos += " | Pessoa ⬆ACIMA"  
                expected += " | deve mover ⬆CIMA (tilt>0)"  
                if tilt_speed > 0:  
                    actual += f" | movendo ⬆CIMA (tilt={tilt_speed:+.2f})"  
                else:  
                    actual += f" | ⚠️ ERRO! movendo ⬇BAIXO (tilt={tilt_speed:+.2f})"  
                    status = "❌"  
            elif error_y > 0.05:  
                person_pos += " | Pessoa ⬇ABAIXO"  
                expected += " | deve mover ⬇BAIXO (tilt<0)"  
                if tilt_speed < 0:  
                    actual += f" | movendo ⬇BAIXO (tilt={tilt_speed:+.2f})"  
                else:  
                    actual += f" | ⚠️ ERRO! movendo ⬆CIMA (tilt={tilt_speed:+.2f})"  
                    status = "❌"  
            else:  
                person_pos += " | Pessoa ●CENTRO-Y"  
                expected += " | tilt ok"  
                actual += f" | tilt={tilt_speed:+.2f}"  
  
            print(f"{status} [{boost_label}] {person_pos}")  
            print(f"   Esperado: {expected}")  
            print(f"   Real: {actual} | dist={distance:.3f}")  
  
            # Send continuous move command  
            if self.ptz_service and self.profile_token:  
                request = self.ptz_service.create_type('ContinuousMove')  
                request.ProfileToken = self.profile_token  
                request.Velocity = {  
                    'PanTilt': {'x': pan_speed, 'y': tilt_speed},  
                    'Zoom': {'x': 0.0}  
                }  
                self.ptz_service.ContinuousMove(request)  
  
                # Adaptive stop time based on distance  
                if distance > 0.4:  
                    stop_delay = 0.15  
                elif distance > 0.2:  
                    stop_delay = 0.12  
                else:  
                    stop_delay = 0.08  
  
                # Schedule stop  
                threading.Timer(stop_delay, self.ptz_stop).start()  
  
                # Wait for movement to complete  
                time.sleep(stop_delay + 0.05)  
  
        except Exception as e:  
            print(f"❌ PID tracking error: {e}")  
        finally:  
            self.tracking_move_lock.release()  
  
    def _execute_tracking_move(self, offset_x, offset_y, distance):  
        """Execute PTZ movement in background thread - COMBINED pan+tilt simultaneously"""  
  
        # CRITICAL: Use lock to prevent simultaneous commands!  
        # Without this, multiple threads send conflicting commands        # and camera keeps moving even when person is centered        if not self.tracking_move_lock.acquire(blocking=False):  
            # Another command is already executing, skip this one  
            print(f"⏭ Skipping move (already moving)")  
            return  
  
        try:  
            # Calculate bounding box size (stored from last detection)  
            bbox_width = 0  
            bbox_height = 0  
            if self.tracking_target:  
                x1, y1, x2, y2 = self.tracking_target  
                bbox_width = x2 - x1  
                bbox_height = y2 - y1  
  
            # Calculate bbox area ratio (relative to frame)  
            # Small bbox = person far away = needs MORE sensitivity            # Large bbox = person close = needs LESS sensitivity            bbox_area_ratio = (bbox_width * bbox_height) / (1920 * 1080)  # Assume max resolution  
  
            # SENSITIVITY BOOST for small bounding boxes            # Person far away (small bbox) gets 2-3x boost in speed            # Person close (large bbox) gets normal speed            if bbox_area_ratio < 0.01:  # Very small (< 1% of frame)  
                sensitivity_multiplier = 3.0  
                print(f"📏 BOOST x3.0 (tiny bbox: {bbox_width}x{bbox_height})")  
            elif bbox_area_ratio < 0.03:  # Small (< 3% of frame)  
                sensitivity_multiplier = 2.5  
                print(f"📏 BOOST x2.5 (small bbox: {bbox_width}x{bbox_height})")  
            elif bbox_area_ratio < 0.06:  # Medium-small (< 6% of frame)  
                sensitivity_multiplier = 2.0  
                print(f"📏 BOOST x2.0 (med bbox: {bbox_width}x{bbox_height})")  
            elif bbox_area_ratio < 0.12:  # Medium (< 12% of frame)  
                sensitivity_multiplier = 1.5  
            else:  # Large bbox (person close)  
                sensitivity_multiplier = 1.0  
  
            # ADAPTIVE SPEED based on distance  
            # Farther = faster, closer = slower (smoother)            if distance > 0.6:  
                # Very far: maximum speed  
                base_speed = 1.0  
            elif distance > 0.4:  
                # Far: high speed  
                base_speed = 0.75  
            elif distance > 0.25:  
                # Medium distance: medium-high speed  
                base_speed = 0.6  
            elif distance > 0.15:  
                # Getting close: medium speed  
                base_speed = 0.45  
            elif distance > 0.08:  
                # Close: slower for precision  
                base_speed = 0.3  
            else:  
                # Very close: very slow for final centering  
                base_speed = 0.2  
  
            # Apply sensitivity multiplier  
            base_speed = base_speed * sensitivity_multiplier  
  
            # ============ COMBINED MOVEMENT (CALIBRADO) ============  
            # Baseado em calibração real:            # offset_x NEGATIVO (esquerda) → mover LEFT  (pan NEGATIVO)            # offset_x POSITIVO (direita)  → mover RIGHT (pan POSITIVO)            # offset_y NEGATIVO (acima)    → mover UP    (tilt POSITIVO)            # offset_y POSITIVO (abaixo)   → mover DOWN  (tilt NEGATIVO)  
            # Pan: DIRETO - offset já está no sentido correto            pan_speed = offset_x * base_speed  
  
            # Tilt: INVERTIDO - offset_y positivo (pessoa abaixo) = tilt negativo (mover baixo)  
            tilt_speed = -offset_y * base_speed  
  
            # Clamp speeds to valid range (allow boost to go higher, but not exceed ONVIF limits)  
            # With 3x boost, we can reach 3.0, but ONVIF max is 1.0            pan_speed = max(-1.0, min(1.0, pan_speed))  
            tilt_speed = max(-1.0, min(1.0, tilt_speed))  
  
            # Debug output with bbox info  
            direction = ""  
            if abs(offset_x) > 0.05:  
                direction += "→RIGHT " if offset_x > 0 else "←LEFT "  
            if abs(offset_y) > 0.05:  
                direction += "⬇DOWN" if offset_y > 0 else "⬆UP"  
  
            print(f"🎯 MOVE: dist={distance:.2f} speed={base_speed:.2f} bbox={bbox_width}x{bbox_height} {direction} | "                  f"pan={pan_speed:+.2f} tilt={tilt_speed:+.2f}")  
  
            # Send COMBINED ContinuousMove command (pan+tilt together)  
            request = self.ptz_service.create_type('ContinuousMove')  
            request.ProfileToken = self.profile_token  
            request.Velocity = {  
                'PanTilt': {'x': pan_speed, 'y': tilt_speed},  # Both at same time!  
                'Zoom': {'x': 0.0}  
            }  
            self.ptz_service.ContinuousMove(request)  
  
            # ADAPTIVE STOP TIME based on speed  
            # Faster movements need slightly longer to execute            # Slower movements can stop sooner            if base_speed > 0.7:  
                stop_delay = 0.12  # Fast movement  
            elif base_speed > 0.4:  
                stop_delay = 0.10  # Medium movement  
            else:  
                stop_delay = 0.08  # Slow/precise movement  
  
            # Schedule stop (non-blocking)            threading.Timer(stop_delay, self.ptz_stop).start()  
  
            # IMPORTANT: Add delay before releasing lock to prevent rapid re-entry  
            # This gives camera time to actually move before processing next command            time.sleep(stop_delay + 0.05)  # Wait for movement to complete  
  
        except Exception as e:  
            print(f"❌ Tracking move error: {e}")  
        finally:  
            # ALWAYS release lock, even if error occurs  
            self.tracking_move_lock.release()  
  
    def check_tracking_timeout(self):  
        """Check if tracking should return to preset"""  
        if self.tracking_active and self.tracking_last_seen:  
            elapsed = time.time() - self.tracking_last_seen  
  
            if elapsed > self.tracking_return_delay:  
                self.return_from_tracking()  
  
    def return_from_tracking(self):  
        """Return to preset after tracking"""  
        if not self.tracking_active:  
            return  
  
        print(f"🔙 Camera {self.camera_id} returning from tracking")  
  
        # Return to saved position  
        if self.tracking_return_preset:  
            self.goto_preset(self.tracking_return_preset)  
  
        # Resume patrol if it was active  
        if self.patrol_paused_for_tracking:  
            self.patrol_paused_for_tracking = False  
  
        self.tracking_active = False  
        self.tracking_target = None  
        self.tracking_return_preset = None  
  
  
class MultiCameraSystem:  
    """Multi-camera management system"""  
  
    def __init__(self, root):  
        self.root = root  
        self.cameras = {}  # camera_id: CameraController  
        self.current_camera = None  
        self.view_mode = "single"  # single, grid2x2, grid3x3  
  
        # Detection        self.model = None  
        self.device = 'cuda' if AI_AVAILABLE and torch.cuda.is_available() else 'cpu'  
        self.detection_enabled = False  
        self.detection_threshold = 0.5  
  
        # Recording  
        self.save_path = Path("../detections")  
        self.save_path.mkdir(exist_ok=True)  
        (self.save_path / "images").mkdir(exist_ok=True)  
        (self.save_path / "videos").mkdir(exist_ok=True)  
  
        self.max_storage_gb = 5.0  
        self.video_duration = 10  
        self.recording_cameras = {}  
  
        # Presets (shared across cameras)  
        self.saved_presets = self.load_presets()  
  
        # Statistics  
        self.total_detections = 0  
        self.last_detection_time = None  
  
        # GUI  
        self.video_labels = {}  
        self.video_width = 960  
        self.video_height = 540  
  
        # Initialize  
        if AI_AVAILABLE:  
            self.load_ai_model()  
  
        self.create_gui()  
  
        # Add default camera  
        self.add_default_camera()  
  
    def load_ai_model(self):  
        """Load YOLO model"""  
        try:  
            print("Loading AI model...")  
            self.model = YOLO('../yolov8n.pt')  
            if self.device == 'cuda':  
                self.model.to('cuda')  
            print(f"✅ Model loaded on {self.device.upper()}")  
        except Exception as e:  
            print(f"❌ Model load error: {e}")  
            self.model = None  
  
    def add_default_camera(self):  
        """Add default camera"""  
        camera_config = {  
            'rtsp_url': "rtsp://192.168.15.154:554/user=mdnx_password=hF7kakck_channel=0_stream=1&onvif=0.sdp?real_stream",  
            'camera_ip': "192.168.15.154",  
            'camera_port': 8899,  
            'username': "mdnx",  
            'password': "hF7kakck"  
        }  
  
        self.add_camera("Camera 1", camera_config)  
  
    def add_camera(self, name, config):  
        """Add new camera"""  
        camera_id = len(self.cameras) + 1  
  
        camera = CameraController(  
            camera_id,  
            config['rtsp_url'],  
            config['camera_ip'],  
            config['camera_port'],  
            config['username'],  
            config['password'],  
            parent_system=self  # Pass reference to access UI variables  
        )  
  
        self.cameras[name] = camera  
  
        if self.current_camera is None:  
            self.current_camera = name  
  
        self.update_camera_list()  
        print(f"✅ Camera added: {name}")  
  
    def create_gui(self):  
        """Create main GUI"""  
        self.root.title("PTZ Multi-Camera System - AI Auto-Tracking")  
        self.root.geometry("1800x950")  
        self.root.configure(bg='#1e1e1e')  
  
        # Colors  
        self.bg_dark = '#1e1e1e'  
        self.bg_medium = '#2d2d2d'  
        self.bg_light = '#3d3d3d'  
        self.accent = '#007acc'  
        self.success = '#28a745'  
        self.warning = '#ffc107'  
        self.danger = '#dc3545'  
  
        # Main container  
        main_container = tk.Frame(self.root, bg=self.bg_dark)  
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)  
  
        # TOP BAR - Camera selection and view mode  
        self.create_top_bar(main_container)  
  
        # MAIN AREA  
        content_area = tk.Frame(main_container, bg=self.bg_dark)  
        content_area.pack(fill=tk.BOTH, expand=True, pady=5)  
  
        # LEFT PANEL - PTZ Controls  
        left_panel = tk.Frame(content_area, bg=self.bg_medium, width=280)  
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 5))  
        left_panel.pack_propagate(False)  
        self.create_ptz_panel(left_panel)  
  
        # CENTER PANEL - Video Display  
        center_panel = tk.Frame(content_area, bg=self.bg_dark)  
        center_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)  
        self.create_video_panel(center_panel)  
  
        # RIGHT PANEL - Detection & Settings  
        right_panel = tk.Frame(content_area, bg=self.bg_medium, width=340)  
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(5, 0))  
        right_panel.pack_propagate(False)  
        self.create_settings_panel(right_panel)  
  
        # Start processing  
        self.process_frames()  
        self.update_statistics()  
  
    def create_top_bar(self, parent):  
        """Create top bar with camera selection"""  
        top_bar = tk.Frame(parent, bg=self.bg_medium, height=60)  
        top_bar.pack(fill=tk.X, pady=(0, 5))  
        top_bar.pack_propagate(False)  
  
        # Title  
        tk.Label(top_bar, text="🎥 MULTI-CAMERA SYSTEM", bg=self.bg_medium,  
                 fg='white', font=('Arial', 14, 'bold')).pack(side=tk.LEFT, padx=15)  
  
        # Camera selector  
        tk.Label(top_bar, text="Camera:", bg=self.bg_medium, fg='#888',  
                 font=('Arial', 10)).pack(side=tk.LEFT, padx=(20, 5))  
  
        self.camera_combo = ttk.Combobox(top_bar, width=15, state='readonly')  
        self.camera_combo.pack(side=tk.LEFT, padx=5)  
        self.camera_combo.bind('<<ComboboxSelected>>', self.on_camera_changed)  
  
        # Add camera button  
        tk.Button(top_bar, text="➕ ADD CAMERA", bg=self.success, fg='white',  
                  font=('Arial', 9, 'bold'), relief=tk.FLAT, cursor='hand2',  
                  command=self.show_add_camera_dialog).pack(side=tk.LEFT, padx=10)  
  
        # View mode selector  
        tk.Label(top_bar, text="View:", bg=self.bg_medium, fg='#888',  
                 font=('Arial', 10)).pack(side=tk.LEFT, padx=(20, 5))  
  
        view_frame = tk.Frame(top_bar, bg=self.bg_medium)  
        view_frame.pack(side=tk.LEFT, padx=5)  
  
        tk.Button(view_frame, text="1", command=lambda: self.set_view_mode("single"),  
                  bg=self.bg_light, fg='white', width=3, relief=tk.FLAT,  
                  cursor='hand2').pack(side=tk.LEFT, padx=2)  
        tk.Button(view_frame, text="2×2", command=lambda: self.set_view_mode("grid2x2"),  
                  bg=self.bg_light, fg='white', width=3, relief=tk.FLAT,  
                  cursor='hand2').pack(side=tk.LEFT, padx=2)  
        tk.Button(view_frame, text="3×3", command=lambda: self.set_view_mode("grid3x3"),  
                  bg=self.bg_light, fg='white', width=3, relief=tk.FLAT,  
                  cursor='hand2').pack(side=tk.LEFT, padx=2)  
  
        # Play/Stop all  
        tk.Button(top_bar, text="▶ PLAY ALL", bg=self.success, fg='white',  
                  font=('Arial', 9, 'bold'), relief=tk.FLAT, cursor='hand2',  
                  command=self.play_all_cameras).pack(side=tk.RIGHT, padx=5)  
        tk.Button(top_bar, text="⬛ STOP ALL", bg=self.danger, fg='white',  
                  font=('Arial', 9, 'bold'), relief=tk.FLAT, cursor='hand2',  
                  command=self.stop_all_cameras).pack(side=tk.RIGHT, padx=5)  
  
    def create_ptz_panel(self, parent):  
        """Create PTZ control panel"""  
        tk.Label(parent, text="PTZ CONTROLS", bg=self.bg_medium, fg='white',  
                 font=('Arial', 12, 'bold')).pack(pady=10)  
  
        # Position display  
        pos_frame = tk.Frame(parent, bg=self.bg_light)  
        pos_frame.pack(fill=tk.X, padx=10, pady=5)  
  
        tk.Label(pos_frame, text="POSITION", bg=self.bg_light, fg='#888',  
                 font=('Arial', 8, 'bold')).pack(pady=(5, 2))  
  
        self.position_label = tk.Label(pos_frame, text="P: 0.00 | T: 0.00 | Z: 0.00",  
                                       bg=self.bg_light, fg=self.accent, font=('Consolas', 8))  
        self.position_label.pack(pady=(0, 5))  
  
        # Direction controls  
        direction_frame = tk.Frame(parent, bg=self.bg_medium)  
        direction_frame.pack(pady=10)  
  
        btn_style = {  
            'width': 4, 'height': 2, 'bg': self.bg_light, 'fg': 'white',  
            'font': ('Arial', 14, 'bold'), 'relief': tk.FLAT,  
            'activebackground': self.accent, 'cursor': 'hand2', 'bd': 0  
        }  
  
        tk.Button(direction_frame, text="▲", command=lambda: self.move_current_camera("up"),  
                  **btn_style).grid(row=0, column=1, padx=2, pady=2)  
        tk.Button(direction_frame, text="◄", command=lambda: self.move_current_camera("left"),  
                  **btn_style).grid(row=1, column=0, padx=2, pady=2)  
        tk.Button(direction_frame, text="⊙", command=self.stop_current_camera,  
                  width=4, height=2, bg=self.accent, fg='white', font=('Arial', 12, 'bold'),  
                  relief=tk.FLAT, cursor='hand2', bd=0).grid(row=1, column=1, padx=2, pady=2)  
        tk.Button(direction_frame, text="►", command=lambda: self.move_current_camera("right"),  
                  **btn_style).grid(row=1, column=2, padx=2, pady=2)  
        tk.Button(direction_frame, text="▼", command=lambda: self.move_current_camera("down"),  
                  **btn_style).grid(row=2, column=1, padx=2, pady=2)  
  
        # Zoom  
        zoom_frame = tk.Frame(parent, bg=self.bg_medium)  
        zoom_frame.pack(pady=10)  
  
        tk.Label(zoom_frame, text="ZOOM", bg=self.bg_medium, fg='#888',  
                 font=('Arial', 8, 'bold')).pack()  
  
        zoom_btns = tk.Frame(zoom_frame, bg=self.bg_medium)  
        zoom_btns.pack(pady=5)  
  
        tk.Button(zoom_btns, text="⊕", command=lambda: self.zoom_current_camera("in"),  
                  width=5, height=2, bg=self.bg_light, fg='white', font=('Arial', 12, 'bold'),  
                  relief=tk.FLAT, cursor='hand2', bd=0).pack(side=tk.LEFT, padx=3)  
        tk.Button(zoom_btns, text="⊖", command=lambda: self.zoom_current_camera("out"),  
                  width=5, height=2, bg=self.bg_light, fg='white', font=('Arial', 12, 'bold'),  
                  relief=tk.FLAT, cursor='hand2', bd=0).pack(side=tk.LEFT, padx=3)  
  
        # Speed control  
        tk.Label(parent, text="SPEED", bg=self.bg_medium, fg='#888',  
                 font=('Arial', 8, 'bold')).pack(pady=(10, 5))  
  
        self.speed_var = tk.IntVar(value=5)  
        tk.Scale(parent, from_=1, to=10, orient=tk.HORIZONTAL,  
                 variable=self.speed_var, bg=self.bg_medium, fg='white',  
                 troughcolor=self.bg_light, activebackground=self.accent,  
                 highlightthickness=0, length=180, width=12, bd=0).pack()  
  
        # Presets section  
        tk.Label(parent, text="PRESETS", bg=self.bg_medium, fg='white',  
                 font=('Arial', 10, 'bold')).pack(pady=(15, 5))  
  
        # Preset list with scrollbar  
        preset_container = tk.Frame(parent, bg=self.bg_light)  
        preset_container.pack(fill=tk.BOTH, expand=True, padx=10)  
  
        preset_canvas = tk.Canvas(preset_container, bg=self.bg_light, highlightthickness=0)  
        preset_scroll = tk.Scrollbar(preset_container, orient="vertical", command=preset_canvas.yview)  
        self.preset_list_frame = tk.Frame(preset_canvas, bg=self.bg_light)  
  
        self.preset_list_frame.bind("<Configure>",  
                                    lambda e: preset_canvas.configure(scrollregion=preset_canvas.bbox("all")))  
  
        preset_canvas.create_window((0, 0), window=self.preset_list_frame, anchor="nw")  
        preset_canvas.configure(yscrollcommand=preset_scroll.set)  
  
        preset_canvas.pack(side="left", fill="both", expand=True)  
        preset_scroll.pack(side="right", fill="y")  
  
        self.refresh_preset_list()  
  
        # Preset buttons  
        preset_btns = tk.Frame(parent, bg=self.bg_medium)  
        preset_btns.pack(fill=tk.X, padx=10, pady=10)  
  
        tk.Button(preset_btns, text="💾 SAVE", bg=self.accent, fg='white',  
                  font=('Arial', 8, 'bold'), relief=tk.FLAT, cursor='hand2',  
                  command=self.save_preset_dialog).pack(fill=tk.X, pady=2)  
        tk.Button(preset_btns, text="✏️ UPDATE", bg=self.warning, fg='black',  
                  font=('Arial', 8, 'bold'), relief=tk.FLAT, cursor='hand2',  
                  command=self.update_preset_dialog).pack(fill=tk.X, pady=2)  
        tk.Button(preset_btns, text="🗑 DELETE", bg=self.danger, fg='white',  
                  font=('Arial', 8, 'bold'), relief=tk.FLAT, cursor='hand2',  
                  command=self.delete_preset_dialog).pack(fill=tk.X, pady=2)  
  
        self.update_position_display()  
  
    def create_video_panel(self, parent):  
        """Create video display panel"""  
        # Header  
        header = tk.Frame(parent, bg=self.bg_medium, height=50)  
        header.pack(fill=tk.X, pady=(0, 10))  
        header.pack_propagate(False)  
  
        tk.Label(header, text="LIVE VIDEO FEED", bg=self.bg_medium, fg='white',  
                 font=('Arial', 12, 'bold')).pack(side=tk.LEFT, padx=15)  
  
        self.fps_label = tk.Label(header, text="FPS: 0", bg=self.bg_medium,  
                                  fg='#888', font=('Arial', 9))  
        self.fps_label.pack(side=tk.RIGHT, padx=15)  
  
        # Video container  
        self.video_container = tk.Frame(parent, bg='#000000', relief=tk.FLAT, bd=2)  
        self.video_container.pack(fill=tk.BOTH, expand=True)  
  
        # Single view label  
        self.single_video_label = tk.Label(self.video_container, bg='#000000',  
                                           width=self.video_width, height=self.video_height)  
        self.single_video_label.pack(anchor=tk.CENTER)  
  
        # Status bar  
        status_bar = tk.Frame(parent, bg=self.bg_medium, height=35)  
        status_bar.pack(fill=tk.X, pady=(10, 0))  
        status_bar.pack_propagate(False)  
  
        self.status_label = tk.Label(status_bar, text="⚫ STOPPED", bg=self.bg_medium,  
                                     fg='#888', font=('Arial', 9))  
        self.status_label.pack(side=tk.LEFT, padx=15)  
  
    def create_settings_panel(self, parent):  
        """Create settings panel"""  
        # Create notebook for tabs  
        notebook = ttk.Notebook(parent)  
        notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)  
  
        # Detection tab  
        detection_tab = tk.Frame(notebook, bg=self.bg_light)  
        notebook.add(detection_tab, text="Detection")  
        self.create_detection_tab(detection_tab)  
  
        # Auto-Tracking tab  
        tracking_tab = tk.Frame(notebook, bg=self.bg_light)  
        notebook.add(tracking_tab, text="Auto-Track")  
        self.create_tracking_tab(tracking_tab)  
  
        # Patrol tab  
        patrol_tab = tk.Frame(notebook, bg=self.bg_light)  
        notebook.add(patrol_tab, text="Patrol")  
        self.create_patrol_tab(patrol_tab)  
  
        # Storage tab  
        storage_tab = tk.Frame(notebook, bg=self.bg_light)  
        notebook.add(storage_tab, text="Storage")  
        self.create_storage_tab(storage_tab)  
  
        # Advanced Settings tab (TODOS OS PARÂMETROS AJUSTÁVEIS)  
        advanced_tab = tk.Frame(notebook, bg=self.bg_light)  
        notebook.add(advanced_tab, text="⚙️ Advanced")  
        self.create_advanced_settings_tab(advanced_tab)  
  
    def create_detection_tab(self, parent):  
        """Create detection settings tab"""  
        # Detection toggle  
        tk.Label(parent, text="PERSON DETECTION", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(10, 5))  
  
        self.detection_button = tk.Button(parent, text="⚪ DISABLED",  
                                          bg='#6c757d', fg='white',  
                                          font=('Arial', 11, 'bold'), relief=tk.FLAT,  
                                          cursor='hand2', command=self.toggle_detection)  
        self.detection_button.pack(fill=tk.X, padx=15, pady=5)  
  
        # Threshold  
        tk.Label(parent, text="DETECTION THRESHOLD", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(15, 5))  
  
        threshold_frame = tk.Frame(parent, bg=self.bg_light)  
        threshold_frame.pack()  
  
        self.threshold_var = tk.DoubleVar(value=0.5)  
        tk.Scale(threshold_frame, from_=0.1, to=0.9, resolution=0.05,  
                 orient=tk.HORIZONTAL, variable=self.threshold_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=200, width=12, bd=0).pack(side=tk.LEFT)  
  
        self.threshold_label = tk.Label(threshold_frame, text="0.50",  
                                        bg=self.bg_light, fg=self.accent,  
                                        font=('Arial', 10, 'bold'), width=5)  
        self.threshold_label.pack(side=tk.LEFT, padx=10)  
  
        # Statistics  
        tk.Label(parent, text="STATISTICS", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(20, 5))  
  
        self.stats_detections = tk.Label(parent, text="Detections: 0",  
                                         bg=self.bg_light, fg='white', font=('Arial', 9))  
        self.stats_detections.pack(pady=2)  
  
        self.stats_last = tk.Label(parent, text="Last: Never",  
                                   bg=self.bg_light, fg='white', font=('Arial', 9))  
        self.stats_last.pack(pady=2)  
  
    def create_tracking_tab(self, parent):  
        """Create auto-tracking settings tab"""  
        tk.Label(parent, text="AUTO-TRACKING", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(10, 5))  
  
        # Enable/Disable tracking  
        self.tracking_button = tk.Button(parent, text="⚪ DISABLED",  
                                         bg='#6c757d', fg='white',  
                                         font=('Arial', 11, 'bold'), relief=tk.FLAT,  
                                         cursor='hand2', command=self.toggle_tracking)  
        self.tracking_button.pack(fill=tk.X, padx=15, pady=5)  
  
        tk.Label(parent, text="When enabled, camera will automatically\nfollow detected persons",  
                 bg=self.bg_light, fg='#888', font=('Arial', 8)).pack(pady=5)  
  
        # Toggle visual overlay  
        self.show_tracking_overlay_var = tk.BooleanVar(value=True)  
        tk.Checkbutton(parent, text="📊 Show tracking overlay (center, lines, etc)",  
                      variable=self.show_tracking_overlay_var, bg=self.bg_light, fg='white',  
                      selectcolor=self.bg_medium, activebackground=self.bg_light,  
                      activeforeground='white', font=('Arial', 9)).pack(anchor='w', padx=15, pady=(10, 5))  
  
        # Dead zone (tolerance) slider  
        tk.Label(parent, text="DEAD ZONE (Tolerance)", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(15, 5))  
  
        tk.Label(parent, text="Smaller = More aggressive tracking\nLarger = More tolerance (less jitter)",  
                bg=self.bg_light, fg='#666', font=('Arial', 7)).pack(pady=(0, 5))  
  
        dead_zone_frame = tk.Frame(parent, bg=self.bg_light)  
        dead_zone_frame.pack(pady=5)  
  
        self.dead_zone_var = tk.DoubleVar(value=0.03)  # Reduzido de 0.08 para 0.03 (3%)  
  
        tk.Scale(dead_zone_frame, from_=0.01, to=0.15, resolution=0.01,  
                orient=tk.HORIZONTAL, variable=self.dead_zone_var,  
                bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                activebackground=self.accent, highlightthickness=0,  
                length=200, width=12, bd=0).pack(side=tk.LEFT)  
  
        self.dead_zone_label = tk.Label(dead_zone_frame, text="3%",  
                                        bg=self.bg_light, fg=self.accent,  
                                        font=('Arial', 10, 'bold'), width=5)  
        self.dead_zone_label.pack(side=tk.LEFT, padx=10)  
  
        # Update label on change  
        self.dead_zone_var.trace('w', lambda *args: self.dead_zone_label.config(  
            text=f"{int(self.dead_zone_var.get() * 100)}%"))  
  
        # Return delay  
        tk.Label(parent, text="RETURN DELAY (seconds)", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(20, 5))  
  
        delay_frame = tk.Frame(parent, bg=self.bg_light)  
        delay_frame.pack()  
  
        tk.Label(delay_frame, text="After tracking:", bg=self.bg_light,  
                 fg='white', font=('Arial', 8)).pack(side=tk.LEFT, padx=5)  
  
        self.tracking_delay_var = tk.IntVar(value=5)  
        delay_spin = tk.Spinbox(delay_frame, from_=3, to=30,  
                                textvariable=self.tracking_delay_var, width=5,  
                                bg=self.bg_medium, fg='white', font=('Arial', 9),  
                                relief=tk.FLAT, bd=1, buttonbackground=self.bg_medium,  
                                command=self.update_tracking_delay)  
        delay_spin.pack(side=tk.LEFT)  
  
        tk.Label(parent, text="Time before returning to\noriginal position/patrol",  
                 bg=self.bg_light, fg='#888', font=('Arial', 8)).pack(pady=5)  
  
        # TRACKING SPEED MODE  
        tk.Label(parent, text="TRACKING SPEED", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(20, 5))  
  
        speed_mode_frame = tk.Frame(parent, bg=self.bg_light)  
        speed_mode_frame.pack(pady=5)  
  
        self.speed_mode_var = tk.StringVar(value="auto")  
  
        speed_modes = [  
            ("🤖 Auto", "auto", "Ajusta automaticamente\nbaseado no movimento"),  
            ("🐌 Lento", "slow", "Movimentos suaves\ne precisos"),  
            ("⚡ Médio", "medium", "Velocidade\nbalanceada"),  
            ("🚀 Rápido", "fast", "Acompanha objetos\nrápidos")  
        ]  
  
        for label, value, tooltip in speed_modes:  
            btn = tk.Radiobutton(speed_mode_frame, text=label, value=value,  
                                variable=self.speed_mode_var, bg=self.bg_light,  
                                fg='white', selectcolor=self.bg_medium,  
                                activebackground=self.bg_light, font=('Arial', 8),  
                                command=self.update_speed_mode)  
            btn.pack(anchor=tk.W, padx=15)  
  
        self.speed_mode_label = tk.Label(parent, text="🤖 Modo AUTO ativo\nAjusta baseado no movimento",  
                                        bg=self.bg_light, fg=self.accent,  
                                        font=('Arial', 8))  
        self.speed_mode_label.pack(pady=5)  
  
        # Center tolerance  
        tk.Label(parent, text="CENTER TOLERANCE", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(20, 5))  
  
        tolerance_frame = tk.Frame(parent, bg=self.bg_light)  
        tolerance_frame.pack()  
  
        self.tolerance_var = tk.DoubleVar(value=0.15)  
        tk.Scale(tolerance_frame, from_=0.05, to=0.30, resolution=0.05,  
                 orient=tk.HORIZONTAL, variable=self.tolerance_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=200, width=12, bd=0,  
                 command=self.update_tolerance).pack(side=tk.LEFT)  
  
        self.tolerance_label = tk.Label(tolerance_frame, text="15%",  
                                        bg=self.bg_light, fg=self.accent,  
                                        font=('Arial', 10, 'bold'), width=5)  
        self.tolerance_label.pack(side=tk.LEFT, padx=10)  
  
        tk.Label(parent, text="How centered target must be\nbefore stopping movement",  
                 bg=self.bg_light, fg='#888', font=('Arial', 8)).pack(pady=5)  
  
        # Status  
        tk.Label(parent, text="STATUS", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(20, 5))  
  
        self.tracking_status_label = tk.Label(parent, text="🔵 Inactive",  
                                              bg=self.bg_light, fg='white',  
                                              font=('Arial', 9))  
        self.tracking_status_label.pack(pady=5)  
  
        # ===== DEBUG RECORDING =====  
        tk.Label(parent, text="DEBUG RECORDING", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(20, 5))  
  
        tk.Label(parent, text="Grava vídeo com overlays visuais\nmostrando posição, erro e comandos",  
                bg=self.bg_light, fg='#666', font=('Arial', 7)).pack(pady=(0, 5))  
  
        self.debug_record_button = tk.Button(parent, text="🎥 START DEBUG REC",  
                                             bg='#6c757d', fg='white',  
                                             font=('Arial', 10, 'bold'), relief=tk.FLAT,  
                                             cursor='hand2', command=self.toggle_debug_recording)  
        self.debug_record_button.pack(fill=tk.X, padx=15, pady=5)  
  
        self.debug_status_label = tk.Label(parent, text="⚫ Not Recording",  
                                           bg=self.bg_light, fg='#888',  
                                           font=('Arial', 8))  
        self.debug_status_label.pack(pady=2)  
  
    def create_patrol_tab(self, parent):  
        """Create patrol settings tab"""  
        tk.Label(parent, text="PATROL SYSTEM", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(10, 5))  
  
        # Interval  
        interval_frame = tk.Frame(parent, bg=self.bg_light)  
        interval_frame.pack(pady=5)  
  
        tk.Label(interval_frame, text="Interval (sec):", bg=self.bg_light,  
                 fg='white', font=('Arial', 8)).pack(side=tk.LEFT, padx=5)  
  
        self.patrol_interval_var = tk.IntVar(value=5)  
        interval_spin = tk.Spinbox(interval_frame, from_=3, to=60,  
                                   textvariable=self.patrol_interval_var, width=5,  
                                   bg=self.bg_medium, fg='white', font=('Arial', 9),  
                                   relief=tk.FLAT, bd=1, buttonbackground=self.bg_medium)  
        interval_spin.pack(side=tk.LEFT)  
  
        # Preset selection  
        tk.Label(parent, text="SELECT PRESETS FOR PATROL", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(15, 5))  
  
        # Preset checkboxes  
        preset_scroll_frame = tk.Frame(parent, bg=self.bg_light)  
        preset_scroll_frame.pack(fill=tk.BOTH, expand=True, padx=10)  
  
        preset_canvas = tk.Canvas(preset_scroll_frame, bg=self.bg_light,  
                                  highlightthickness=0, height=150)  
        preset_scrollbar = tk.Scrollbar(preset_scroll_frame, orient="vertical",  
                                        command=preset_canvas.yview)  
  
        self.patrol_preset_frame = tk.Frame(preset_canvas, bg=self.bg_light)  
        self.patrol_preset_frame.bind("<Configure>",  
                                      lambda e: preset_canvas.configure(scrollregion=preset_canvas.bbox("all")))  
  
        preset_canvas.create_window((0, 0), window=self.patrol_preset_frame, anchor="nw")  
        preset_canvas.configure(yscrollcommand=preset_scrollbar.set)  
  
        preset_canvas.pack(side="left", fill="both", expand=True)  
        preset_scrollbar.pack(side="right", fill="y")  
  
        self.patrol_preset_vars = {}  
        self.refresh_patrol_presets()  
  
        # Select all/none buttons  
        select_btns = tk.Frame(parent, bg=self.bg_light)  
        select_btns.pack(fill=tk.X, padx=10, pady=5)  
  
        tk.Button(select_btns, text="✓ All", command=self.select_all_patrol_presets,  
                  bg=self.bg_medium, fg='white', font=('Arial', 8),  
                  relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)  
        tk.Button(select_btns, text="✗ None", command=self.select_no_patrol_presets,  
                  bg=self.bg_medium, fg='white', font=('Arial', 8),  
                  relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)  
  
        # Patrol control  
        self.patrol_button = tk.Button(parent, text="▶ START PATROL",  
                                       bg=self.success, fg='white',  
                                       font=('Arial', 10, 'bold'), relief=tk.FLAT,  
                                       cursor='hand2', command=self.toggle_patrol)  
        self.patrol_button.pack(fill=tk.X, padx=15, pady=10)  
  
        self.patrol_status_label = tk.Label(parent, text="Patrol: Inactive",  
                                            bg=self.bg_light, fg='#888', font=('Arial', 9))  
        self.patrol_status_label.pack(pady=5)  
  
        tk.Label(parent, text="⚠️ Auto-tracking will pause patrol\nand resume after tracking",  
                 bg=self.bg_light, fg='#666', font=('Arial', 7)).pack(pady=5)  
  
    def create_storage_tab(self, parent):  
        """Create storage settings tab"""  
        tk.Label(parent, text="STORAGE SETTINGS", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(10, 5))  
  
        # Max storage  
        max_storage_ctrl = tk.Frame(parent, bg=self.bg_light)  
        max_storage_ctrl.pack(pady=5)  
  
        tk.Label(max_storage_ctrl, text="Max Storage (GB):", bg=self.bg_light,  
                 fg='white', font=('Arial', 8)).pack(side=tk.LEFT, padx=5)  
  
        self.storage_var = tk.DoubleVar(value=5.0)  
        storage_spin = tk.Spinbox(max_storage_ctrl, from_=1, to=50,  
                                  textvariable=self.storage_var, width=5,  
                                  bg=self.bg_medium, fg='white', font=('Arial', 9),  
                                  relief=tk.FLAT, bd=1, buttonbackground=self.bg_medium)  
        storage_spin.pack(side=tk.LEFT)  
  
        # Video duration  
        video_dur_ctrl = tk.Frame(parent, bg=self.bg_light)  
        video_dur_ctrl.pack(pady=5)  
  
        tk.Label(video_dur_ctrl, text="Video Duration (s):", bg=self.bg_light,  
                 fg='white', font=('Arial', 8)).pack(side=tk.LEFT, padx=5)  
  
        self.duration_var = tk.IntVar(value=10)  
        duration_spin = tk.Spinbox(video_dur_ctrl, from_=5, to=30,  
                                   textvariable=self.duration_var, width=5,  
                                   bg=self.bg_medium, fg='white', font=('Arial', 9),  
                                   relief=tk.FLAT, bd=1, buttonbackground=self.bg_medium)  
        duration_spin.pack(side=tk.LEFT)  
  
        # Storage info  
        tk.Label(parent, text="CURRENT USAGE", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(15, 5))  
  
        self.stats_storage = tk.Label(parent, text="Storage: 0 MB",  
                                      bg=self.bg_light, fg='white', font=('Arial', 9))  
        self.stats_storage.pack(pady=2)  
  
        # Buttons  
        tk.Button(parent, text="🗑 CLEANUP OLD FILES", bg=self.warning, fg='black',  
                  font=('Arial', 9, 'bold'), relief=tk.FLAT, cursor='hand2',  
                  command=self.cleanup_storage).pack(fill=tk.X, padx=15, pady=10)  
  
        tk.Button(parent, text="📁 OPEN FOLDER", bg=self.accent, fg='white',  
                  font=('Arial', 9, 'bold'), relief=tk.FLAT, cursor='hand2',  
                  command=self.open_detections_folder).pack(fill=tk.X, padx=15, pady=5)  
  
    # Camera management  
    def update_camera_list(self):  
        """Update camera combo box"""  
        self.camera_combo['values'] = list(self.cameras.keys())  
        if self.current_camera:  
            self.camera_combo.set(self.current_camera)  
  
    def on_camera_changed(self, event=None):  
        """Handle camera selection change"""  
        selected = self.camera_combo.get()  
        if selected in self.cameras:  
            self.current_camera = selected  
            print(f"📷 Switched to {selected}")  
  
    def show_add_camera_dialog(self):  
        """Show dialog to add new camera"""  
        dialog = tk.Toplevel(self.root)  
        dialog.title("Add Camera")  
        dialog.geometry("400x350")  
        dialog.configure(bg=self.bg_medium)  
        dialog.transient(self.root)  
        dialog.grab_set()  
  
        tk.Label(dialog, text="ADD NEW CAMERA", bg=self.bg_medium, fg='white',  
                 font=('Arial', 12, 'bold')).pack(pady=10)  
  
        # Form  
        form = tk.Frame(dialog, bg=self.bg_medium)  
        form.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)  
  
        entries = {}  
        fields = [  
            ("Camera Name:", "name"),  
            ("RTSP URL:", "rtsp_url"),  
            ("Camera IP:", "camera_ip"),  
            ("ONVIF Port:", "camera_port"),  
            ("Username:", "username"),  
            ("Password:", "password")  
        ]  
  
        for i, (label, key) in enumerate(fields):  
            tk.Label(form, text=label, bg=self.bg_medium, fg='white',  
                     font=('Arial', 9)).grid(row=i, column=0, sticky='w', pady=5)  
  
            entry = tk.Entry(form, bg=self.bg_light, fg='white', font=('Arial', 9),  
                             relief=tk.FLAT, bd=2)  
            entry.grid(row=i, column=1, sticky='ew', pady=5, padx=(10, 0))  
            entries[key] = entry  
  
            # Default values  
            if key == "camera_port":  
                entry.insert(0, "8899")  
  
        form.grid_columnconfigure(1, weight=1)  
  
        def add_camera():  
            config = {  
                'rtsp_url': entries['rtsp_url'].get(),  
                'camera_ip': entries['camera_ip'].get(),  
                'camera_port': int(entries['camera_port'].get()),  
                'username': entries['username'].get(),  
                'password': entries['password'].get()  
            }  
  
            name = entries['name'].get() or f"Camera {len(self.cameras) + 1}"  
  
            if not config['rtsp_url'] or not config['camera_ip']:  
                messagebox.showerror("Error", "Please fill required fields!")  
                return  
  
            self.add_camera(name, config)  
            dialog.destroy()  
  
        # Buttons  
        btn_frame = tk.Frame(dialog, bg=self.bg_medium)  
        btn_frame.pack(fill=tk.X, padx=20, pady=10)  
  
        tk.Button(btn_frame, text="ADD CAMERA", command=add_camera,  
                  bg=self.success, fg='white', font=('Arial', 10, 'bold'),  
                  relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)  
        tk.Button(btn_frame, text="CANCEL", command=dialog.destroy,  
                  bg=self.danger, fg='white', font=('Arial', 10, 'bold'),  
                  relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)  
  
    def set_view_mode(self, mode):  
        """Set video view mode"""  
        self.view_mode = mode  
        print(f"View mode: {mode}")  
        # TODO: Implement grid views  
  
    def play_all_cameras(self):  
        """Start all cameras"""  
        for camera in self.cameras.values():  
            camera.start_capture()  
        self.status_label.config(text="🔴 LIVE", fg=self.danger)  
  
    def stop_all_cameras(self):  
        """Stop all cameras"""  
        for camera in self.cameras.values():  
            camera.stop_capture()  
        self.status_label.config(text="⚫ STOPPED", fg='#888')  
  
    # PTZ Controls  
    def move_current_camera(self, direction):  
        """Move current camera"""  
        if self.current_camera and self.current_camera in self.cameras:  
            camera = self.cameras[self.current_camera]  
            speed = self.speed_var.get() / 10.0  
            camera.ptz_move(direction, speed)  
            self.root.after(500, lambda: camera.ptz_stop())  
  
    def stop_current_camera(self):  
        """Stop current camera movement"""  
        if self.current_camera and self.current_camera in self.cameras:  
            camera = self.cameras[self.current_camera]  
            camera.ptz_stop()  
  
    def zoom_current_camera(self, direction):  
        """Zoom current camera"""  
        if self.current_camera and self.current_camera in self.cameras:  
            camera = self.cameras[self.current_camera]  
            speed = self.speed_var.get() / 10.0  
            camera.ptz_zoom(direction, speed)  
            self.root.after(500, lambda: camera.ptz_stop())  
  
    def update_position_display(self):  
        """Update position display"""  
        try:  
            if hasattr(self, 'position_label') and self.position_label.winfo_exists():  
                if self.current_camera and self.current_camera in self.cameras:  
                    camera = self.cameras[self.current_camera]  
                    pos = camera.manual_position  
                    text = f"P: {pos['pan']:+.2f} | T: {pos['tilt']:+.2f} | Z: {pos['zoom']:+.2f}"  
                    self.position_label.config(text=text)  
                self.root.after(500, self.update_position_display)  
        except:  
            pass  
  
    # Preset Management  
    def refresh_preset_list(self):  
        """Refresh preset list"""  
        for widget in self.preset_list_frame.winfo_children():  
            widget.destroy()  
  
        if not self.saved_presets:  
            tk.Label(self.preset_list_frame, text="No presets",  
                     fg='#888', bg=self.bg_light, font=('Arial', 9)).pack(pady=10)  
        else:  
            for name, position in self.saved_presets.items():  
                has_native = 'native_token' in position  
                icon = "🎯" if has_native else "📍"  
                bg_color = '#2e7d32' if has_native else '#555555'  
  
                btn = tk.Button(self.preset_list_frame, text=f"{icon} {name}",  
                                command=lambda p=position: self.goto_preset(p),  
                                bg=bg_color, fg='white', font=('Arial', 9),  
                                relief=tk.FLAT, cursor='hand2', anchor='w',  
                                width=18, height=2)  
                btn.pack(fill=tk.X, pady=2, padx=5)  
  
    def refresh_patrol_presets(self):  
        """Refresh patrol preset checkboxes"""  
        for widget in self.patrol_preset_frame.winfo_children():  
            widget.destroy()  
  
        self.patrol_preset_vars = {}  
  
        for name in self.saved_presets.keys():  
            var = tk.BooleanVar(value=True)  
            self.patrol_preset_vars[name] = var  
  
            cb = tk.Checkbutton(self.patrol_preset_frame, text=name,  
                                variable=var, bg=self.bg_light, fg='white',  
                                font=('Arial', 9), selectcolor=self.bg_medium,  
                                activebackground=self.bg_light, cursor='hand2')  
            cb.pack(anchor='w', pady=2, padx=10)  
  
    def select_all_patrol_presets(self):  
        """Select all presets for patrol"""  
        for var in self.patrol_preset_vars.values():  
            var.set(True)  
  
    def select_no_patrol_presets(self):  
        """Deselect all presets for patrol"""  
        for var in self.patrol_preset_vars.values():  
            var.set(False)  
  
    def save_preset_dialog(self):  
        """Save new preset"""  
        name = simpledialog.askstring("Save Preset", "Enter preset name:")  
        if not name:  
            return  
  
        if name in self.saved_presets:  
            if not messagebox.askyesno("Overwrite", f"Preset '{name}' exists. Overwrite?"):  
                return  
  
        if self.current_camera and self.current_camera in self.cameras:  
            camera = self.cameras[self.current_camera]  
            position = camera.manual_position.copy()  
  
            # Try create native preset  
            try:  
                if camera.ptz_service and camera.profile_token:  
                    preset_request = camera.ptz_service.create_type('SetPreset')  
                    preset_request.ProfileToken = camera.profile_token  
                    preset_request.PresetName = name  
                    token = camera.ptz_service.SetPreset(preset_request)  
                    position['native_token'] = token  
            except:  
                pass  
  
            self.saved_presets[name] = position  
            self.save_presets()  
            self.refresh_preset_list()  
            self.refresh_patrol_presets()  
            messagebox.showinfo("Success", f"Preset '{name}' saved!")  
  
    def update_preset_dialog(self):  
        """Update existing preset"""  
        if not self.saved_presets:  
            messagebox.showinfo("Info", "No presets to update!")  
            return  
  
        # Show selection dialog  
        dialog = tk.Toplevel(self.root)  
        dialog.title("Update Preset")  
        dialog.geometry("300x400")  
        dialog.configure(bg=self.bg_medium)  
        dialog.transient(self.root)  
        dialog.grab_set()  
  
        tk.Label(dialog, text="SELECT PRESET TO UPDATE", bg=self.bg_medium,  
                 fg='white', font=('Arial', 11, 'bold')).pack(pady=10)  
  
        # List  
        listbox_frame = tk.Frame(dialog, bg=self.bg_light)  
        listbox_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)  
  
        scrollbar = tk.Scrollbar(listbox_frame)  
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)  
  
        listbox = tk.Listbox(listbox_frame, bg=self.bg_light, fg='white',  
                             font=('Arial', 10), yscrollcommand=scrollbar.set,  
                             relief=tk.FLAT, bd=0, selectmode=tk.SINGLE)  
        listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)  
        scrollbar.config(command=listbox.yview)  
  
        for name in self.saved_presets.keys():  
            listbox.insert(tk.END, name)  
  
        def update_selected():  
            selection = listbox.curselection()  
            if not selection:  
                messagebox.showwarning("Warning", "Please select a preset!")  
                return  
  
            name = listbox.get(selection[0])  
  
            if self.current_camera and self.current_camera in self.cameras:  
                camera = self.cameras[self.current_camera]  
                position = camera.manual_position.copy()  
  
                # Update native preset if exists  
                if 'native_token' in self.saved_presets[name]:  
                    try:  
                        if camera.ptz_service and camera.profile_token:  
                            # Delete old  
                            del_req = camera.ptz_service.create_type('RemovePreset')  
                            del_req.ProfileToken = camera.profile_token  
                            del_req.PresetToken = self.saved_presets[name]['native_token']  
                            camera.ptz_service.RemovePreset(del_req)  
  
                            # Create new  
                            preset_request = camera.ptz_service.create_type('SetPreset')  
                            preset_request.ProfileToken = camera.profile_token  
                            preset_request.PresetName = name  
                            token = camera.ptz_service.SetPreset(preset_request)  
                            position['native_token'] = token  
                    except:  
                        pass  
  
                self.saved_presets[name] = position  
                self.save_presets()  
                self.refresh_preset_list()  
                messagebox.showinfo("Success", f"Preset '{name}' updated!")  
                dialog.destroy()  
  
        # Buttons  
        btn_frame = tk.Frame(dialog, bg=self.bg_medium)  
        btn_frame.pack(fill=tk.X, padx=20, pady=10)  
  
        tk.Button(btn_frame, text="UPDATE", command=update_selected,  
                  bg=self.warning, fg='black', font=('Arial', 10, 'bold'),  
                  relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)  
        tk.Button(btn_frame, text="CANCEL", command=dialog.destroy,  
                  bg=self.danger, fg='white', font=('Arial', 10, 'bold'),  
                  relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)  
  
    def delete_preset_dialog(self):  
        """Delete preset"""  
        name = simpledialog.askstring("Delete", "Enter preset name to delete:")  
        if name and name in self.saved_presets:  
            # Try delete native preset  
            if 'native_token' in self.saved_presets[name]:  
                try:  
                    if self.current_camera and self.current_camera in self.cameras:  
                        camera = self.cameras[self.current_camera]  
                        if camera.ptz_service and camera.profile_token:  
                            del_req = camera.ptz_service.create_type('RemovePreset')  
                            del_req.ProfileToken = camera.profile_token  
                            del_req.PresetToken = self.saved_presets[name]['native_token']  
                            camera.ptz_service.RemovePreset(del_req)  
                except:  
                    pass  
  
            del self.saved_presets[name]  
            self.save_presets()  
            self.refresh_preset_list()  
            self.refresh_patrol_presets()  
            messagebox.showinfo("Success", f"Preset '{name}' deleted!")  
  
    def goto_preset(self, position):  
        """Go to preset"""  
        if self.current_camera and self.current_camera in self.cameras:  
            camera = self.cameras[self.current_camera]  
            camera.goto_preset(position)  
  
    # Detection  
    def toggle_detection(self):  
        """Toggle detection"""  
        if not AI_AVAILABLE or self.model is None:  
            messagebox.showerror("Error", "AI model not available!\n\nInstall: pip install torch ultralytics")  
            return  
  
        self.detection_enabled = not self.detection_enabled  
  
        if self.detection_enabled:  
            self.detection_button.config(text="🟢 ENABLED", bg=self.success)  
        else:  
            self.detection_button.config(text="⚪ DISABLED", bg='#6c757d')  
  
    def update_speed_mode(self):  
        """Update tracking speed mode"""  
        mode = self.speed_mode_var.get()  
  
        # Update all cameras  
        for camera in self.cameras.values():  
            camera.tracking_speed_mode = mode  
  
        # Update label  
        mode_labels = {  
            "auto": "🤖 Modo AUTO ativo\nAjusta baseado no movimento",  
            "slow": "🐌 Modo LENTO ativo\nMovimentos suaves",  
            "medium": "⚡ Modo MÉDIO ativo\nVelocidade balanceada",  
            "fast": "🚀 Modo RÁPIDO ativo\nAcompanha objetos rápidos"  
        }  
  
        self.speed_mode_label.config(text=mode_labels.get(mode, "Modo desconhecido"))  
        print(f"🎯 Tracking speed mode changed to: {mode.upper()}")  
  
    def update_threshold(self, value):  
        """Update detection threshold"""  
        self.detection_threshold = float(value)  
        self.threshold_label.config(text=f"{self.detection_threshold:.2f}")  
  
    def detect_persons(self, frame, camera):  
        """Detect persons in frame - optimized for smooth video"""  
        if not self.detection_enabled or self.model is None:  
            return frame, []  
  
        try:  
            # Get frame dimensions  
            frame_h, frame_w = frame.shape[:2]  
            center_x = frame_w // 2  
            center_y = frame_h // 2  
  
            # Draw overlay elements ONLY if enabled  
            show_overlay = self.show_tracking_overlay_var.get()  
  
            if show_overlay:  
                # CENTRO FIXO DO FRAME (referência estática)  
                # Este é o ponto de referência - onde a câmera QUER centralizar                reference_color = (150, 150, 150)  # Cinza claro (discreto)  
                cv2.circle(frame, (center_x, center_y), 3, reference_color, 1)  
                cv2.line(frame, (center_x - 15, center_y), (center_x + 15, center_y), reference_color, 1)  
                cv2.line(frame, (center_x, center_y - 15), (center_x, center_y + 15), reference_color, 1)  
  
                # Draw dead zone rectangle around reference center  
                dead_zone = self.dead_zone_var.get()  
                dz_w = int(frame_w * dead_zone)  
                dz_h = int(frame_h * dead_zone)  
                cv2.rectangle(frame,  
                             (center_x - dz_w, center_y - dz_h),  
                             (center_x + dz_w, center_y + dz_h),  
                             (100, 100, 255), 1)  # Red rectangle  
  
                # Label                dead_zone_pct = int(dead_zone * 100)  
                cv2.putText(frame, f"TARGET ZONE (DZ:{dead_zone_pct}%)", (center_x - 80, center_y - dz_h - 10),  
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, reference_color, 1)  
  
            # Run detection (YOLOv8 is fast enough on GPU/CPU)  
            results = self.model(frame, verbose=False)  
            detections = []  
            largest_detection = None  
            max_area = 0  
  
            for result in results:  
                boxes = result.boxes  
                for box in boxes:  
                    if int(box.cls[0]) == 0:  # Person class  
                        confidence = float(box.conf[0])  
  
                        if confidence >= self.detection_threshold:  
                            x1, y1, x2, y2 = map(int, box.xyxy[0])  
  
                            # Calculate area to find largest (closest) person  
                            area = (x2 - x1) * (y2 - y1)  
  
                            # Calculate center of bounding box  
                            bbox_center_x = (x1 + x2) // 2  
                            bbox_center_y = (y1 + y2) // 2  
  
                            detection = {  
                                'bbox': (x1, y1, x2, y2),  
                                'confidence': confidence,  
                                'area': area,  
                                'center': (bbox_center_x, bbox_center_y)  
                            }  
                            detections.append(detection)  
  
                            # Track largest person  
                            if area > max_area:  
                                max_area = area  
                                largest_detection = detection  
  
                            # Draw box (green for largest, cyan for others)  
                            color = (0, 255, 0) if area == max_area else (0, 200, 200)  
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)  
  
                            # Draw label  
                            label = f"Person {confidence:.2f}"  
                            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)  
                            cv2.rectangle(frame, (x1, y1 - 25), (x1 + w + 10, y1), color, -1)  
                            cv2.putText(frame, label, (x1 + 5, y1 - 8),  
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)  
  
            # MIRA ATIVA: Desenha crosshair em cima da pessoa sendo rastreada  
            if show_overlay and largest_detection:  
                bbox_center_x, bbox_center_y = largest_detection['center']  
  
                # MIRA DE TRACKING (amarela/verde - ativa)  
                crosshair_color = (0, 255, 255)  # Amarelo brilhante  
                crosshair_size = 40  
                crosshair_thickness = 3  
  
                # Círculo externo (animado)  
                cv2.circle(frame, (bbox_center_x, bbox_center_y), 35, crosshair_color, 2)  
                cv2.circle(frame, (bbox_center_x, bbox_center_y), 5, crosshair_color, -1)  
  
                # Cruz da mira  
                cv2.line(frame, (bbox_center_x - crosshair_size, bbox_center_y),  
                        (bbox_center_x + crosshair_size, bbox_center_y), crosshair_color, crosshair_thickness)  
                cv2.line(frame, (bbox_center_x, bbox_center_y - crosshair_size),  
                        (bbox_center_x, bbox_center_y + crosshair_size), crosshair_color, crosshair_thickness)  
  
                # Linha conectando bbox center ao centro do frame (mostra distância/erro)  
                cv2.line(frame, (bbox_center_x, bbox_center_y),  
                        (center_x, center_y), (0, 255, 0), 2)  
  
                # Calcular erros normalizados (IGUAL AO CÓDIGO DE TRACKING)  
                error_x = (bbox_center_x - center_x) / (frame_w / 2.0)  
                error_y = (bbox_center_y - center_y) / (frame_h / 2.0)  
  
                # Distância do alvo ao centro (em pixels e %)  
                dist_x = abs(bbox_center_x - center_x)  
                dist_y = abs(bbox_center_y - center_y)  
                dist_total = int(((bbox_center_x - center_x)**2 + (bbox_center_y - center_y)**2)**0.5)  
                dist_pct = (dist_total / (frame_w/2)) * 100  
  
                # INDICADORES DE DIREÇÃO (baseado no erro)  
                arrow_color = (0, 255, 255)  # Amarelo  
                arrow_length = 60  
                arrow_thickness = 3  
  
                # Determinar direção do movimento ESPERADO  
                move_text = "MOVE: "  
                if abs(error_x) > 0.05:  
                    if error_x < 0:  # Pessoa à ESQUERDA  
                        move_text += "←LEFT "  
                        # Seta para ESQUERDA  
                        cv2.arrowedLine(frame, (50, 50), (50 - arrow_length, 50),  
                                       arrow_color, arrow_thickness, tipLength=0.4)  
                    else:  # Pessoa à DIREITA  
                        move_text += "→RIGHT "  
                        # Seta para DIREITA  
                        cv2.arrowedLine(frame, (50, 50), (50 + arrow_length, 50),  
                                       arrow_color, arrow_thickness, tipLength=0.4)  
  
                if abs(error_y) > 0.05:  
                    if error_y < 0:  # Pessoa ACIMA  
                        move_text += "⬆UP"  
                        # Seta para CIMA  
                        cv2.arrowedLine(frame, (50, 50), (50, 50 - arrow_length),  
                                       arrow_color, arrow_thickness, tipLength=0.4)  
                    else:  # Pessoa ABAIXO  
                        move_text += "⬇DOWN"  
                        # Seta para BAIXO  
                        cv2.arrowedLine(frame, (50, 50), (50, 50 + arrow_length),  
                                       arrow_color, arrow_thickness, tipLength=0.4)  
  
                # Status text  
                status_text = f"TRACKING: {dist_total}px ({dist_pct:.1f}%)"  
                cv2.putText(frame, status_text, (bbox_center_x - 80, bbox_center_y - 55),  
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, crosshair_color, 2)  
  
                # Mostrar erro normalizado e direção esperada  
                error_text = f"Err: X={error_x:+.2f} Y={error_y:+.2f}"  
                cv2.putText(frame, error_text, (10, frame_h - 60),  
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)  
  
                cv2.putText(frame, move_text, (10, frame_h - 30),  
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, arrow_color, 2)  
  
            # Handle detections (non-blocking)  
            if detections and largest_detection:  
                # Save detection in background thread to avoid blocking  
                threading.Thread(target=self._save_detection_async,  
                               args=(frame.copy(), camera), daemon=True).start()  
  
                # Auto-tracking on largest person (non-blocking)  
                if camera.tracking_enabled:  
                    camera.start_auto_tracking(largest_detection['bbox'], frame.shape)  
  
                    # ===== DEBUG RECORDING =====  
                    if camera.debug_recording:  
                        # Preparar dados para debug  
                        detection_data = {  
                            'bbox': largest_detection['bbox'],  
                            'center': largest_detection['center'],  
                            'confidence': largest_detection['confidence']  
                        }  
  
                        # Pegar dados de tracking se existirem  
                        tracking_data = getattr(camera, 'last_tracking_data', None)  
  
                        # Adicionar overlays debug  
                        frame = camera.debug_recorder.add_debug_overlays(  
                            frame, detection_data, tracking_data  
                        )  
  
                        # Logar frame  
                        camera.debug_recorder.log_frame(  
                            detection_data, tracking_data, command_sent=True  
                        )  
  
                        # Gravar frame  
                        camera.debug_recorder.write_frame(frame)  
            else:  
                # Check tracking timeout  
                camera.check_tracking_timeout()  
  
                # Se está gravando debug mas sem detecção  
                if camera.debug_recording:  
                    tracking_data = {  
                        'state': 'waiting',  
                        'error_x': 0.0,  
                        'error_y': 0.0,  
                        'distance': 0.0,  
                        'pan_speed': 0.0,  
                        'tilt_speed': 0.0,  
                        'dead_zone': camera.tracking_dead_zone  
                    }  
  
                    frame = camera.debug_recorder.add_debug_overlays(  
                        frame, None, tracking_data  
                    )  
                    camera.debug_recorder.log_frame(None, tracking_data, command_sent=False)  
                    camera.debug_recorder.write_frame(frame)  
  
            return frame, detections  
  
        except Exception as e:  
            print(f"Detection error: {e}")  
            return frame, []  
  
    def _save_detection_async(self, frame, camera):  
        """Save detection image in background to avoid blocking video"""  
        try:  
            timestamp = datetime.now()  
            image_name = f"detection_{camera.camera_id}_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"  
            image_path = self.save_path / "images" / image_name  
            cv2.imwrite(str(image_path), frame)  
  
            self.total_detections += 1  
            self.last_detection_time = timestamp  
        except Exception as e:  
            print(f"Save detection error: {e}")  
  
    def handle_detection(self, frame, camera, detections):  
        """Handle person detection (DEPRECATED - now using _save_detection_async)"""  
        pass  
  
    # Tracking  
    def toggle_tracking(self):  
        """Toggle auto-tracking"""  
        if self.current_camera and self.current_camera in self.cameras:  
            camera = self.cameras[self.current_camera]  
            camera.tracking_enabled = not camera.tracking_enabled  
  
            if camera.tracking_enabled:  
                self.tracking_button.config(text="🟢 ENABLED", bg=self.success)  
                self.tracking_status_label.config(text="🟢 Active", fg=self.success)  
            else:  
                self.tracking_button.config(text="⚪ DISABLED", bg='#6c757d')  
                self.tracking_status_label.config(text="🔵 Inactive", fg='#888')  
                camera.tracking_active = False  
  
    def toggle_debug_recording(self):  
        """Toggle debug recording for tracking analysis"""  
        if not self.current_camera or self.current_camera not in self.cameras:  
            messagebox.showwarning("Warning", "Selecione uma câmera primeiro!")  
            return  
  
        camera = self.cameras[self.current_camera]  
  
        if not camera.debug_recording:  
            # Iniciar gravação  
            try:  
                # Pegar tamanho do frame atual  
                if camera.current_frame is not None:  
                    h, w = camera.current_frame.shape[:2]  
                    frame_size = (w, h)  
                else:  
                    frame_size = (1920, 1080)  # Default  
  
                video_path = camera.debug_recorder.start_recording(frame_size, fps=30)  
                camera.debug_recording = True  
  
                self.debug_record_button.config(text="🔴 RECORDING...", bg=self.danger)  
                self.debug_status_label.config(text="🔴 Recording", fg=self.danger)  
  
                messagebox.showinfo("Debug Recording",  
                                   f"Gravação DEBUG iniciada!\n\n"  
                                   f"Vídeo: {video_path}\n\n"  
                                   f"O vídeo mostrará:\n"  
                                   f"• Posição real da pessoa\n"  
                                   f"• Centro que está tentando alcançar\n"  
                                   f"• Erros e comandos enviados\n"  
                                   f"• Histórico de movimentos\n\n"  
                                   f"Logs detalhados serão salvos em JSON.")  
  
                print(f"🎥 DEBUG Recording started for camera {camera.camera_id}")  
  
            except Exception as e:  
                messagebox.showerror("Error", f"Erro ao iniciar gravação: {e}")  
                print(f"❌ Debug recording error: {e}")  
        else:  
            # Parar gravação  
            try:  
                camera.debug_recorder.stop_recording()  
                camera.debug_recording = False  
  
                self.debug_record_button.config(text="🎥 START DEBUG REC", bg='#6c757d')  
                self.debug_status_label.config(text="⚫ Not Recording", fg='#888')  
  
                # Abrir pasta  
                import subprocess  
                debug_dir = camera.debug_recorder.output_dir  
                subprocess.Popen(['xdg-open', str(debug_dir)])  
  
                messagebox.showinfo("Debug Recording",  
                                   f"Gravação DEBUG finalizada!\n\n"  
                                   f"Arquivos salvos em:\n{debug_dir}\n\n"  
                                   f"Arquivos criados:\n"  
                                   f"• Vídeo com overlays visuais\n"  
                                   f"• Log JSON com todos os frames\n"  
                                   f"• Relatório de análise TXT\n\n"  
                                   f"A pasta foi aberta automaticamente.")  
  
                print(f"🎬 DEBUG Recording stopped for camera {camera.camera_id}")  
  
            except Exception as e:  
                messagebox.showerror("Error", f"Erro ao parar gravação: {e}")  
                print(f"❌ Debug stop error: {e}")  
                self.tracking_status_label.config(text="🔵 Inactive", fg='#888')  
                camera.tracking_active = False  
  
    def update_tracking_delay(self):  
        """Update tracking return delay"""  
        delay = self.tracking_delay_var.get()  
        for camera in self.cameras.values():  
            camera.tracking_return_delay = delay  
  
    def update_tolerance(self, value):  
        """Update center tolerance"""  
        tolerance = float(value)  
        self.tolerance_label.config(text=f"{int(tolerance * 100)}%")  
        for camera in self.cameras.values():  
            camera.tracking_center_tolerance = tolerance  
  
    # Patrol  
    def toggle_patrol(self):  
        """Toggle patrol"""  
        if self.current_camera and self.current_camera in self.cameras:  
            camera = self.cameras[self.current_camera]  
  
            if not camera.patrol_active:  
                self.start_patrol(camera)  
            else:  
                self.stop_patrol(camera)  
  
    def start_patrol(self, camera):  
        """Start patrol"""  
        # Get selected presets  
        selected_presets = []  
        for name, var in self.patrol_preset_vars.items():  
            if var.get() and name in self.saved_presets:  
                selected_presets.append(self.saved_presets[name])  
  
        if len(selected_presets) < 2:  
            messagebox.showwarning("Patrol", "Select at least 2 presets for patrol!")  
            return  
  
        camera.patrol_selected_presets = selected_presets  
        camera.patrol_active = True  
        camera.patrol_current_index = 0  
  
        self.patrol_button.config(text="⬛ STOP PATROL", bg=self.danger)  
        self.patrol_status_label.config(text="Patrol: Active", fg=self.success)  
  
        threading.Thread(target=self.patrol_loop, args=(camera,), daemon=True).start()  
  
    def stop_patrol(self, camera):  
        """Stop patrol"""  
        camera.patrol_active = False  
        self.patrol_button.config(text="▶ START PATROL", bg=self.success)  
        self.patrol_status_label.config(text="Patrol: Inactive", fg='#888')  
  
    def patrol_loop(self, camera):  
        """Patrol loop"""  
        interval = self.patrol_interval_var.get()  
  
        while camera.patrol_active:  
            # Skip if tracking is active  
            if camera.tracking_active or camera.patrol_paused_for_tracking:  
                time.sleep(0.5)  
                continue  
  
            # Go to next preset  
            if camera.patrol_selected_presets:  
                position = camera.patrol_selected_presets[camera.patrol_current_index]  
                camera.goto_preset(position)  
  
                camera.patrol_current_index = (camera.patrol_current_index + 1) % len(camera.patrol_selected_presets)  
  
            # Wait for interval  
            for _ in range(interval * 10):  
                if not camera.patrol_active or camera.tracking_active:  
                    break  
                time.sleep(0.1)  
  
    # Storage  
    def cleanup_storage(self):  
        """Cleanup old files"""  
        try:  
            total_size = 0  
            all_files = []  
  
            for folder in ['images', 'videos']:  
                folder_path = self.save_path / folder  
                for file_path in folder_path.iterdir():  
                    if file_path.is_file():  
                        size = file_path.stat().st_size  
                        mtime = file_path.stat().st_mtime  
                        total_size += size  
                        all_files.append((file_path, size, mtime))  
  
            current_gb = total_size / (1024 ** 3)  
            max_gb = self.storage_var.get()  
  
            if current_gb <= max_gb:  
                messagebox.showinfo("Storage OK",  
                                    f"Current: {current_gb:.2f} GB\n"  
                                    f"Limit: {max_gb:.2f} GB\n\n"  
                                    f"No cleanup needed!")  
                return  
  
            # Sort by modification time (oldest first)  
            all_files.sort(key=lambda x: x[2])  
  
            # Delete oldest files  
            deleted_count = 0  
            freed_space = 0  
  
            for file_path, size, mtime in all_files:  
                if current_gb <= max_gb:  
                    break  
  
                try:  
                    file_path.unlink()  
                    current_gb -= size / (1024 ** 3)  
                    freed_space += size  
                    deleted_count += 1  
                except:  
                    pass  
  
            messagebox.showinfo("Cleanup Complete",  
                                f"Deleted: {deleted_count} file(s)\n"  
                                f"Freed: {freed_space / (1024 ** 2):.2f} MB\n"  
                                f"Current: {current_gb:.2f} GB")  
  
        except Exception as e:  
            messagebox.showerror("Error", f"Cleanup failed: {e}")  
  
    def open_detections_folder(self):  
        """Open detections folder"""  
        try:  
            import subprocess  
            import platform  
  
            if platform.system() == 'Windows':  
                os.startfile(self.save_path)  
            elif platform.system() == 'Darwin':  
                subprocess.Popen(['open', self.save_path])  
            else:  
                subprocess.Popen(['xdg-open', self.save_path])  
        except:  
            messagebox.showinfo("Folder", f"Detections folder:\n{self.save_path}")  
  
    # Frame processing  
    def process_frames(self):  
        """Process frames from cameras"""  
        try:  
            if self.current_camera and self.current_camera in self.cameras:  
                camera = self.cameras[self.current_camera]  
  
                if camera.is_playing:  
                    frame = camera.get_frame()  
  
                    if frame is not None:  
                        # Detect persons  
                        frame, detections = self.detect_persons(frame, camera)  
  
                        # Add overlay  
                        self.add_overlay(frame, camera, len(detections))  
  
                        # Display  
                        self.display_frame(frame)  
  
            self.root.after(33, self.process_frames)  
        except:  
            pass  
  
    def add_overlay(self, frame, camera, person_count):  
        """Add overlay to frame"""  
        # Detection status  
        if self.detection_enabled:  
            status_text = f"Detection: ON | Persons: {person_count}"  
            cv2.putText(frame, status_text, (10, 30),  
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)  
  
        # Tracking status  
        if camera.tracking_enabled and camera.tracking_active:  
            track_text = "AUTO-TRACKING ACTIVE"  
            cv2.putText(frame, track_text, (10, 60),  
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)  
  
        # Patrol status  
        if camera.patrol_active:  
            patrol_text = f"PATROL: Preset {camera.patrol_current_index + 1}/{len(camera.patrol_selected_presets)}"  
            if camera.patrol_paused_for_tracking:  
                patrol_text += " (PAUSED)"  
            cv2.putText(frame, patrol_text, (10, 90),  
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)  
  
        # Camera name  
        cv2.putText(frame, self.current_camera, (10, frame.shape[0] - 10),  
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)  
  
    def display_frame(self, frame):  
        """Display frame in GUI"""  
        try:  
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  
  
            frame_height, frame_width = frame_rgb.shape[:2]  
            scale = min(self.video_width / frame_width, self.video_height / frame_height)  
  
            new_width = int(frame_width * scale)  
            new_height = int(frame_height * scale)  
  
            frame_resized = cv2.resize(frame_rgb, (new_width, new_height),  
                                       interpolation=cv2.INTER_LINEAR)  
  
            img = Image.fromarray(frame_resized)  
            imgtk = ImageTk.PhotoImage(image=img)  
  
            self.single_video_label.config(image=imgtk)  
            self.single_video_label.image = imgtk  
        except:  
            pass  
  
    # Statistics  
    def update_statistics(self):  
        """Update statistics"""  
        try:  
            if hasattr(self, 'stats_detections'):  
                self.stats_detections.config(text=f"Detections: {self.total_detections}")  
  
                # Storage  
                total_size = 0  
                for folder in ['images', 'videos']:  
                    folder_path = self.save_path / folder  
                    if folder_path.exists():  
                        for file_path in folder_path.iterdir():  
                            if file_path.is_file():  
                                total_size += file_path.stat().st_size  
  
                size_mb = total_size / (1024 ** 2)  
                self.stats_storage.config(text=f"Storage: {size_mb:.1f} MB")  
  
                # Last detection  
                if self.last_detection_time:  
                    last_str = self.last_detection_time.strftime("%H:%M:%S")  
                    self.stats_last.config(text=f"Last: {last_str}")  
  
            self.root.after(2000, self.update_statistics)  
        except:  
            pass  
  
    # Data persistence  
    def load_presets(self):  
        """Load presets from file"""  
        try:  
            config_file = Path("../ptz_presets.json")  
            if config_file.exists():  
                with open(config_file, 'r') as f:  
                    return json.load(f)  
        except:  
            pass  
        return {}  
  
    def save_presets(self):  
        """Save presets to file"""  
        try:  
            config_file = Path("../ptz_presets.json")  
            with open(config_file, 'w') as f:  
                json.dump(self.saved_presets, f, indent=2)  
        except Exception as e:  
            print(f"Save error: {e}")  
  
    def update_advanced_setting(self, param_name, value):  
        """Update advanced setting and apply to all cameras INSTANTLY"""  
        try:  
            # Update UI labels  
            if param_name == 'stop_zone':  
                self.stop_zone_label.config(text=f"{int(value*100)}%")  
                print(f"⚙️ STOP ZONE updated: {value:.2f} ({int(value*100)}%)")  
  
            elif param_name == 'axis_tolerance':  
                self.axis_tolerance_label.config(text=f"{int(value*100)}%")  
                print(f"⚙️ AXIS TOLERANCE updated: {value:.2f} ({int(value*100)}%)")  
  
            elif param_name == 'auto_slow_mult':  
                self.auto_slow_label.config(text=f"{value:.1f}x")  
                print(f"⚙️ AUTO SLOW multiplier updated: {value:.1f}x")  
  
            elif param_name == 'auto_medium_mult':  
                self.auto_medium_label.config(text=f"{value:.1f}x")  
                print(f"⚙️ AUTO MEDIUM multiplier updated: {value:.1f}x")  
  
            elif param_name == 'auto_fast_mult':  
                self.auto_fast_label.config(text=f"{value:.1f}x")  
                print(f"⚙️ AUTO FAST multiplier updated: {value:.1f}x")  
  
            elif param_name == 'auto_turbo_mult':  
                self.auto_turbo_label.config(text=f"{value:.1f}x")  
                print(f"⚙️ AUTO TURBO multiplier updated: {value:.1f}x")  
  
            elif param_name == 'thresh_slow':  
                self.thresh_slow_label.config(text=f"{value}")  
                print(f"⚙️ THRESHOLD SLOW updated: {value} px/s")  
  
            elif param_name == 'thresh_medium':  
                self.thresh_medium_label.config(text=f"{value}")  
                print(f"⚙️ THRESHOLD MEDIUM updated: {value} px/s")  
  
            elif param_name == 'thresh_fast':  
                self.thresh_fast_label.config(text=f"{value}")  
                print(f"⚙️ THRESHOLD FAST updated: {value} px/s")  
  
            elif param_name == 'tracking_interval':  
                self.tracking_interval_label.config(text=f"{value}ms")  
                print(f"⚙️ TRACKING INTERVAL updated: {value}ms")  
  
            # Apply to all cameras INSTANTLY  
            for camera in self.cameras.values():  
                if param_name == 'stop_zone':  
                    # Será lido dinamicamente do start_auto_tracking  
                    pass  
                elif param_name == 'axis_tolerance':  
                    # Será lido dinamicamente do start_auto_tracking  
                    pass  
                elif param_name == 'tracking_interval':  
                    camera.tracking_min_interval = value / 1000.0  # Converter ms para segundos  
  
            print(f"✅ Setting '{param_name}' applied to all cameras")  
  
        except Exception as e:  
            print(f"❌ Error updating setting {param_name}: {e}")  
  
    def save_advanced_settings(self):  
        """Save advanced settings to file"""  
        try:  
            settings = {  
                'stop_zone': self.stop_zone_var.get(),  
                'axis_tolerance': self.axis_tolerance_var.get(),  
                'auto_slow_mult': self.auto_slow_mult_var.get(),  
                'auto_medium_mult': self.auto_medium_mult_var.get(),  
                'auto_fast_mult': self.auto_fast_mult_var.get(),  
                'auto_turbo_mult': self.auto_turbo_mult_var.get(),  
                'thresh_slow': self.thresh_slow_var.get(),  
                'thresh_medium': self.thresh_medium_var.get(),  
                'thresh_fast': self.thresh_fast_var.get(),  
                'tracking_interval': self.tracking_interval_var.get()  
            }  
  
            config_file = Path("tracking_advanced_settings.json")  
            with open(config_file, 'w') as f:  
                json.dump(settings, f, indent=2)  
  
            messagebox.showinfo("Settings Saved",  
                               "✅ Advanced settings saved successfully!\n\n"  
                               "Settings will be loaded automatically\n"  
                               "next time you start the application.")  
            print(f"💾 Advanced settings saved to {config_file}")  
  
        except Exception as e:  
            messagebox.showerror("Save Error", f"Failed to save settings:\n{e}")  
            print(f"❌ Save error: {e}")  
  
    def restore_default_settings(self):  
        """Restore default advanced settings"""  
        if not messagebox.askyesno("Restore Defaults",  
                                   "Are you sure you want to restore\n"  
                                   "all settings to default values?"):  
            return  
  
        # Restore defaults  
        self.stop_zone_var.set(0.20)  
        self.axis_tolerance_var.set(0.12)  
        self.auto_slow_mult_var.set(0.8)  
        self.auto_medium_mult_var.set(1.2)  
        self.auto_fast_mult_var.set(1.8)  
        self.auto_turbo_mult_var.set(2.5)  
        self.thresh_slow_var.set(20)  
        self.thresh_medium_var.set(80)  
        self.thresh_fast_var.set(200)  
        self.tracking_interval_var.set(250)  
  
        # Apply to all cameras  
        for camera in self.cameras.values():  
            camera.tracking_min_interval = 0.25  # 250ms  
  
        messagebox.showinfo("Defaults Restored",  
                           "✅ All settings restored to default values!")  
        print("🔄 Advanced settings restored to defaults")  
  
    def load_advanced_settings(self):  
        """Load advanced settings from file"""  
        try:  
            config_file = Path("tracking_advanced_settings.json")  
            if config_file.exists():  
                with open(config_file, 'r') as f:  
                    settings = json.load(f)  
  
                # Apply loaded settings  
                self.stop_zone_var.set(settings.get('stop_zone', 0.20))  
                self.axis_tolerance_var.set(settings.get('axis_tolerance', 0.12))  
                self.auto_slow_mult_var.set(settings.get('auto_slow_mult', 0.8))  
                self.auto_medium_mult_var.set(settings.get('auto_medium_mult', 1.2))  
                self.auto_fast_mult_var.set(settings.get('auto_fast_mult', 1.8))  
                self.auto_turbo_mult_var.set(settings.get('auto_turbo_mult', 2.5))  
                self.thresh_slow_var.set(settings.get('thresh_slow', 20))  
                self.thresh_medium_var.set(settings.get('thresh_medium', 80))  
                self.thresh_fast_var.set(settings.get('thresh_fast', 200))  
                self.tracking_interval_var.set(settings.get('tracking_interval', 250))  
  
                # Apply to cameras  
                interval_seconds = settings.get('tracking_interval', 250) / 1000.0  
                for camera in self.cameras.values():  
                    camera.tracking_min_interval = interval_seconds  
  
                print(f"📂 Advanced settings loaded from {config_file}")  
        except Exception as e:  
            print(f"⚠️ Could not load advanced settings: {e}")  
  
    def on_closing(self):  
        """Clean up on close"""  
        # Stop all cameras  
        for camera in self.cameras.values():  
            camera.patrol_active = False  
            camera.tracking_active = False  
            camera.stop_capture()  
  
        self.root.destroy()  
  
    def create_advanced_settings_tab(self, parent):  
        """Create advanced settings tab with ALL adjustable parameters"""  
  
        # Create scrollable canvas  
        canvas = tk.Canvas(parent, bg=self.bg_light, highlightthickness=0)  
        scrollbar = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)  
        scrollable_frame = tk.Frame(canvas, bg=self.bg_light)  
  
        scrollable_frame.bind(  
            "<Configure>",  
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))  
        )  
  
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")  
        canvas.configure(yscrollcommand=scrollbar.set)  
  
        canvas.pack(side="left", fill="both", expand=True)  
        scrollbar.pack(side="right", fill="y")  
  
        # ===== ZONA DE PARADA =====  
        tk.Label(scrollable_frame, text="🛑 ZONA DE PARADA", bg=self.bg_light, fg=self.accent,  
                 font=('Arial', 10, 'bold')).pack(pady=(10, 5))  
  
        tk.Label(scrollable_frame, text="Distância mínima para PARAR todos os movimentos",  
                 bg=self.bg_light, fg='#888', font=('Arial', 8)).pack()  
  
        stop_zone_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        stop_zone_frame.pack(pady=5)  
  
        self.stop_zone_var = tk.DoubleVar(value=0.20)  
        tk.Scale(stop_zone_frame, from_=0.05, to=0.50, resolution=0.05,  
                 orient=tk.HORIZONTAL, variable=self.stop_zone_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=250, width=12, bd=0,  
                 command=lambda v: self.update_advanced_setting('stop_zone', float(v))).pack(side=tk.LEFT)  
  
        self.stop_zone_label = tk.Label(stop_zone_frame, text="20%",  
                                        bg=self.bg_light, fg=self.accent,  
                                        font=('Arial', 10, 'bold'), width=6)  
        self.stop_zone_label.pack(side=tk.LEFT, padx=10)  
  
        # ===== TOLERÂNCIA POR EIXO =====  
        tk.Label(scrollable_frame, text="📏 TOLERÂNCIA POR EIXO", bg=self.bg_light, fg=self.accent,  
                 font=('Arial', 10, 'bold')).pack(pady=(15, 5))  
  
        tk.Label(scrollable_frame, text="Quanto maior, menos micro-ajustes (evita loop)",  
                 bg=self.bg_light, fg='#888', font=('Arial', 8)).pack()  
  
        axis_tol_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        axis_tol_frame.pack(pady=5)  
  
        self.axis_tolerance_var = tk.DoubleVar(value=0.12)  
        tk.Scale(axis_tol_frame, from_=0.05, to=0.25, resolution=0.01,  
                 orient=tk.HORIZONTAL, variable=self.axis_tolerance_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=250, width=12, bd=0,  
                 command=lambda v: self.update_advanced_setting('axis_tolerance', float(v))).pack(side=tk.LEFT)  
  
        self.axis_tolerance_label = tk.Label(axis_tol_frame, text="12%",  
                                             bg=self.bg_light, fg=self.accent,  
                                             font=('Arial', 10, 'bold'), width=6)  
        self.axis_tolerance_label.pack(side=tk.LEFT, padx=10)  
  
        # ===== VELOCIDADES AUTO MODE =====  
        tk.Label(scrollable_frame, text="🤖 AUTO MODE - MULTIPLICADORES", bg=self.bg_light, fg=self.accent,  
                 font=('Arial', 10, 'bold')).pack(pady=(15, 5))  
  
        # Auto Lento  
        tk.Label(scrollable_frame, text="🐌 Lento (< 20 px/s):", bg=self.bg_light,  
                 fg='white', font=('Arial', 9)).pack(anchor='w', padx=20, pady=(5, 0))  
  
        auto_slow_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        auto_slow_frame.pack(pady=2)  
  
        self.auto_slow_mult_var = tk.DoubleVar(value=0.8)  
        tk.Scale(auto_slow_frame, from_=0.3, to=1.5, resolution=0.1,  
                 orient=tk.HORIZONTAL, variable=self.auto_slow_mult_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=220, width=10, bd=0,  
                 command=lambda v: self.update_advanced_setting('auto_slow_mult', float(v))).pack(side=tk.LEFT)  
  
        self.auto_slow_label = tk.Label(auto_slow_frame, text="0.8x",  
                                        bg=self.bg_light, fg='white',  
                                        font=('Arial', 9), width=5)  
        self.auto_slow_label.pack(side=tk.LEFT, padx=5)  
  
        # Auto Médio  
        tk.Label(scrollable_frame, text="⚡ Médio (20-80 px/s):", bg=self.bg_light,  
                 fg='white', font=('Arial', 9)).pack(anchor='w', padx=20, pady=(5, 0))  
  
        auto_med_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        auto_med_frame.pack(pady=2)  
  
        self.auto_medium_mult_var = tk.DoubleVar(value=1.2)  
        tk.Scale(auto_med_frame, from_=0.5, to=2.0, resolution=0.1,  
                 orient=tk.HORIZONTAL, variable=self.auto_medium_mult_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=220, width=10, bd=0,  
                 command=lambda v: self.update_advanced_setting('auto_medium_mult', float(v))).pack(side=tk.LEFT)  
  
        self.auto_medium_label = tk.Label(auto_med_frame, text="1.2x",  
                                          bg=self.bg_light, fg='white',  
                                          font=('Arial', 9), width=5)  
        self.auto_medium_label.pack(side=tk.LEFT, padx=5)  
  
        # Auto Rápido  
        tk.Label(scrollable_frame, text="🚀 Rápido (80-200 px/s):", bg=self.bg_light,  
                 fg='white', font=('Arial', 9)).pack(anchor='w', padx=20, pady=(5, 0))  
  
        auto_fast_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        auto_fast_frame.pack(pady=2)  
  
        self.auto_fast_mult_var = tk.DoubleVar(value=1.8)  
        tk.Scale(auto_fast_frame, from_=1.0, to=3.0, resolution=0.1,  
                 orient=tk.HORIZONTAL, variable=self.auto_fast_mult_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=220, width=10, bd=0,  
                 command=lambda v: self.update_advanced_setting('auto_fast_mult', float(v))).pack(side=tk.LEFT)  
  
        self.auto_fast_label = tk.Label(auto_fast_frame, text="1.8x",  
                                        bg=self.bg_light, fg='white',  
                                        font=('Arial', 9), width=5)  
        self.auto_fast_label.pack(side=tk.LEFT, padx=5)  
  
        # Auto Turbo  
        tk.Label(scrollable_frame, text="🔥 Turbo (> 200 px/s):", bg=self.bg_light,  
                 fg='white', font=('Arial', 9)).pack(anchor='w', padx=20, pady=(5, 0))  
  
        auto_turbo_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        auto_turbo_frame.pack(pady=2)  
  
        self.auto_turbo_mult_var = tk.DoubleVar(value=2.5)  
        tk.Scale(auto_turbo_frame, from_=1.5, to=4.0, resolution=0.1,  
                 orient=tk.HORIZONTAL, variable=self.auto_turbo_mult_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=220, width=10, bd=0,  
                 command=lambda v: self.update_advanced_setting('auto_turbo_mult', float(v))).pack(side=tk.LEFT)  
  
        self.auto_turbo_label = tk.Label(auto_turbo_frame, text="2.5x",  
                                         bg=self.bg_light, fg='white',  
                                         font=('Arial', 9), width=5)  
        self.auto_turbo_label.pack(side=tk.LEFT, padx=5)  
  
        # ===== LIMIARES DE VELOCIDADE =====  
        tk.Label(scrollable_frame, text="📊 LIMIARES DE VELOCIDADE (px/s)", bg=self.bg_light, fg=self.accent,  
                 font=('Arial', 10, 'bold')).pack(pady=(15, 5))  
  
        # Limiar Lento  
        tk.Label(scrollable_frame, text="Limite Lento → Médio:", bg=self.bg_light,  
                 fg='white', font=('Arial', 9)).pack(anchor='w', padx=20, pady=(5, 0))  
  
        thresh_slow_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        thresh_slow_frame.pack(pady=2)  
  
        self.thresh_slow_var = tk.IntVar(value=20)  
        tk.Scale(thresh_slow_frame, from_=10, to=50, resolution=5,  
                 orient=tk.HORIZONTAL, variable=self.thresh_slow_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=220, width=10, bd=0,  
                 command=lambda v: self.update_advanced_setting('thresh_slow', int(v))).pack(side=tk.LEFT)  
  
        self.thresh_slow_label = tk.Label(thresh_slow_frame, text="20",  
                                          bg=self.bg_light, fg='white',  
                                          font=('Arial', 9), width=5)  
        self.thresh_slow_label.pack(side=tk.LEFT, padx=5)  
  
        # Limiar Médio  
        tk.Label(scrollable_frame, text="Limite Médio → Rápido:", bg=self.bg_light,  
                 fg='white', font=('Arial', 9)).pack(anchor='w', padx=20, pady=(5, 0))  
  
        thresh_med_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        thresh_med_frame.pack(pady=2)  
  
        self.thresh_medium_var = tk.IntVar(value=80)  
        tk.Scale(thresh_med_frame, from_=40, to=150, resolution=10,  
                 orient=tk.HORIZONTAL, variable=self.thresh_medium_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=220, width=10, bd=0,  
                 command=lambda v: self.update_advanced_setting('thresh_medium', int(v))).pack(side=tk.LEFT)  
  
        self.thresh_medium_label = tk.Label(thresh_med_frame, text="80",  
                                            bg=self.bg_light, fg='white',  
                                            font=('Arial', 9), width=5)  
        self.thresh_medium_label.pack(side=tk.LEFT, padx=5)  
  
        # Limiar Rápido  
        tk.Label(scrollable_frame, text="Limite Rápido → Turbo:", bg=self.bg_light,  
                 fg='white', font=('Arial', 9)).pack(anchor='w', padx=20, pady=(5, 0))  
  
        thresh_fast_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        thresh_fast_frame.pack(pady=2)  
  
        self.thresh_fast_var = tk.IntVar(value=200)  
        tk.Scale(thresh_fast_frame, from_=100, to=350, resolution=25,  
                 orient=tk.HORIZONTAL, variable=self.thresh_fast_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=220, width=10, bd=0,  
                 command=lambda v: self.update_advanced_setting('thresh_fast', int(v))).pack(side=tk.LEFT)  
  
        self.thresh_fast_label = tk.Label(thresh_fast_frame, text="200",  
                                          bg=self.bg_light, fg='white',  
                                          font=('Arial', 9), width=5)  
        self.thresh_fast_label.pack(side=tk.LEFT, padx=5)  
  
        # ===== INTERVALO ENTRE COMANDOS =====  
        tk.Label(scrollable_frame, text="⏱️ INTERVALO ENTRE COMANDOS", bg=self.bg_light, fg=self.accent,  
                 font=('Arial', 10, 'bold')).pack(pady=(15, 5))  
  
        interval_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        interval_frame.pack(pady=5)  
  
        self.tracking_interval_var = tk.IntVar(value=250)  
        tk.Scale(interval_frame, from_=100, to=500, resolution=50,  
                 orient=tk.HORIZONTAL, variable=self.tracking_interval_var,  
                 bg=self.bg_light, fg='white', troughcolor=self.bg_medium,  
                 activebackground=self.accent, highlightthickness=0,  
                 length=250, width=12, bd=0,  
                 command=lambda v: self.update_advanced_setting('tracking_interval', int(v))).pack(side=tk.LEFT)  
  
        self.tracking_interval_label = tk.Label(interval_frame, text="250ms",  
                                                bg=self.bg_light, fg=self.accent,  
                                                font=('Arial', 10, 'bold'), width=6)  
        self.tracking_interval_label.pack(side=tk.LEFT, padx=10)  
  
        # ===== BOTÕES DE AÇÃO =====  
        tk.Label(scrollable_frame, text="AÇÕES", bg=self.bg_light, fg='#888',  
                 font=('Arial', 9, 'bold')).pack(pady=(20, 5))  
  
        btn_frame = tk.Frame(scrollable_frame, bg=self.bg_light)  
        btn_frame.pack(fill=tk.X, padx=15, pady=5)  
  
        tk.Button(btn_frame, text="💾 SALVAR CONFIGURAÇÕES",  
                  bg=self.success, fg='white', font=('Arial', 9, 'bold'),  
                  relief=tk.FLAT, cursor='hand2',  
                  command=self.save_advanced_settings).pack(fill=tk.X, pady=2)  
  
        tk.Button(btn_frame, text="🔄 RESTAURAR PADRÕES",  
                  bg=self.warning, fg='black', font=('Arial', 9, 'bold'),  
                  relief=tk.FLAT, cursor='hand2',  
                  command=self.restore_default_settings).pack(fill=tk.X, pady=2)  
  
        tk.Label(scrollable_frame, text="💡 Todas as alterações são aplicadas\nINSTANTANEAMENTE em todas as câmeras",  
                 bg=self.bg_light, fg=self.accent, font=('Arial', 8)).pack(pady=10)  
  
  
if __name__ == "__main__":  
    root = tk.Tk()  
    app = MultiCameraSystem(root)  
    root.protocol("WM_DELETE_WINDOW", app.on_closing)  
    root.mainloop()