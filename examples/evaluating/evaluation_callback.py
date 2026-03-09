
import os
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict
from benchmarl.experiment.callback import Callback


class EvaluationCSVCallback(Callback):
    """Callback for recording detailed evaluation metrics to CSV files"""

    def __init__(
            self,
            save_dir: str = None,
            record_level: str = "episode",
            save_interval: int = 1,
            max_episodes_per_eval: int = None,
            include_tensor_data: bool = True,
            skip_first_episode: bool = True,
            debug: bool = False,
            save_training_data: bool = False  # New parameter: whether to save training data
    ):
        super().__init__()
        self.save_dir = save_dir
        self.record_level = record_level
        self.save_interval = save_interval
        self.max_episodes_per_eval = max_episodes_per_eval
        self.include_tensor_data = include_tensor_data
        self.skip_first_episode = skip_first_episode
        self.debug = debug
        self.save_training_data = save_training_data

        if self.save_dir is None:
            self.save_dir = Path("./evaluation_metrics")
        else:
            self.save_dir = Path(self.save_dir)

        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Define CSV file paths for evaluation mode
        self.episode_csv_path = self.save_dir / "episode_metrics.csv"
        self.omega_em_csv_path = self.save_dir / "omega_em_history.csv"
        self.spectrum_conflict_csv_path = self.save_dir / "spectrum_conflict_history.csv"
        self.comm_quality_send_csv_path = self.save_dir / "comm_quality_send.csv"
        self.comm_quality_recv_csv_path = self.save_dir / "comm_quality_recv.csv"
        self.friendly_detection_csv_path = self.save_dir / "friendly_detection_matrix.csv"
        self.enemy_detection_csv_path = self.save_dir / "enemy_detection_matrix.csv"
        self.spectrum_usage_csv_path = self.save_dir / "spectrum_usage.csv"
        self.friendly_positions_csv_path = self.save_dir / "friendly_positions.csv"
        self.enemy_positions_csv_path = self.save_dir / "enemy_positions.csv"

        # Data storage for evaluation mode
        self.episode_data = []
        self.omega_em_data = []
        self.spectrum_conflict_data = []
        self.comm_quality_send_data = []
        self.comm_quality_recv_data = []
        self.friendly_detection_data = []
        self.enemy_detection_data = []
        self.spectrum_usage_data = []
        self.friendly_positions_data = []
        self.enemy_positions_data = []

        self.evaluation_count = 0
        self.training_step = 0

    def on_evaluation_end(self, rollouts: List) -> None:
        """Process and save data at the end of evaluation"""
        print(f"\n[EvalCallback] on_evaluation_end called with {len(rollouts) if rollouts else 0} rollouts")

        if not rollouts:
            print("[EvalCallback] No rollouts to process!")
            return

        self.evaluation_count += 1
        print(f"[EvalCallback] Processing evaluation #{self.evaluation_count}")

        # Limit number of episodes
        episodes_to_process = rollouts
        if self.max_episodes_per_eval is not None:
            episodes_to_process = rollouts[:self.max_episodes_per_eval]
            print(f"[EvalCallback] Limited to {len(episodes_to_process)} episodes")

        # Process each episode
        processed_count = 0
        for episode_idx, rollout in enumerate(episodes_to_process):
            print(f"[EvalCallback] Processing episode {episode_idx}...")

            # Skip first episode if configured
            if self.skip_first_episode and episode_idx == 0:
                print(f"[EvalCallback] Skipping episode 0 (warm-up episode)")
                continue

            episode_metrics = self._process_episode(rollout, episode_idx, is_evaluation=True)
            if episode_metrics:
                self.episode_data.extend(episode_metrics)
                processed_count += 1
                print(f"[EvalCallback] Successfully processed episode {episode_idx}")
            else:
                print(f"[EvalCallback] No metrics extracted from episode {episode_idx}")

        print(f"[EvalCallback] Processed {processed_count} episodes successfully")

        # Save data
        self._save_to_csv()

        # Print statistics
        self._print_statistics()

    def _process_episode(self, rollout, episode_idx, is_evaluation=True) -> List[Dict]:
        """Process data for a single episode"""

        if self.debug:
            print(f"[EvalCallback] Episode {episode_idx} rollout shape: {rollout.shape}")
            print(f"[EvalCallback] Rollout type: {type(rollout)}")

        episode_summary = defaultdict(list)
        info_found_count = 0

        # Iterate through each timestep in the rollout
        for t in range(rollout.shape[0]):
            try:
                # Try different paths to get info
                info = None
                possible_paths = [
                    ("command", "info"),
                    ("normal", "info"),
                    ("next", "command", "info"),
                    ("next", "normal", "info"),
                    ("next", "agent", "info"),
                    ("next", "agent_0", "info"),
                    ("agent", "info"),
                    ("agent_0", "info"),
                    ("info",),
                ]

                command_info = None
                normal_info = None

                for path in possible_paths:
                    try:
                        current = rollout[t]
                        for key in path:
                            current = current.get(key) if hasattr(current, 'get') else getattr(current, key, None)
                            if current is None:
                                break
                        if current is not None:
                            if "command" in path:
                                command_info = current
                            elif "normal" in path:
                                normal_info = current
                            else:
                                info = current

                            if t == 0 and self.debug:
                                print(f"[EvalCallback] Found info at path: {path}")
                                if current is not None and hasattr(current, 'keys'):
                                    print(f"[EvalCallback] Info keys: {list(current.keys())[:10]}")

                            if info is not None:
                                break
                    except Exception as e:
                        if t == 0 and self.debug:
                            print(f"[EvalCallback] Path {path} failed: {e}")
                        continue

                # If no combined info but we have command or normal info, use one of them
                if info is None:
                    if command_info is not None:
                        info = command_info
                        if t == 0 and self.debug:
                            print(f"[EvalCallback] Using command info")
                    elif normal_info is not None:
                        info = normal_info
                        if t == 0 and self.debug:
                            print(f"[EvalCallback] Using normal info")

                if info is None:
                    if t == 0 and self.debug:
                        print(f"[EvalCallback] No info found via standard paths.")
                    continue
                else:
                    info_found_count += 1

                # Extract scalar metrics
                metrics = self._extract_scalar_metrics(info, is_evaluation)

                # Collect data for episode summary
                for key, value in metrics.items():
                    episode_summary[key].append(value)

                # Extract and save tensor/detailed data
                if self.include_tensor_data:
                    self._extract_and_save_detailed_data(info, t, episode_idx, is_evaluation)

            except Exception as e:
                if t < 3 or t % 100 == 0:
                    print(f"[EvalCallback] Error processing step {t} in episode {episode_idx}: {e}")
                continue

        print(f"[EvalCallback] Episode {episode_idx}: Found info in {info_found_count}/{rollout.shape[0]} steps")

        # Generate episode-level summary data
        if episode_summary:
            episode_record = {
                'evaluation_num' if is_evaluation else 'training_step': self.evaluation_count if is_evaluation else self.training_step,
                'episode': episode_idx,
                'episode_length': rollout.shape[0],
                'info_found_steps': info_found_count,
            }

            # Calculate statistics for each metric
            for key, values in episode_summary.items():
                if values:
                    episode_record[f'{key}_mean'] = float(np.mean(values))
                    episode_record[f'{key}_std'] = float(np.std(values))
                    episode_record[f'{key}_min'] = float(np.min(values))
                    episode_record[f'{key}_max'] = float(np.max(values))
                    episode_record[f'{key}_final'] = float(values[-1])

            return [episode_record]

        return []

    def _extract_scalar_metrics(self, info, is_evaluation=True) -> Dict:
        """Extract scalar metrics from info dictionary or TensorDict"""
        metrics = {}

        # Handle TensorDict or regular dict
        if hasattr(info, 'keys'):
            info_keys = list(info.keys())
        else:
            try:
                if hasattr(info, 'to_dict'):
                    info = info.to_dict()
                    info_keys = list(info.keys())
                else:
                    info_keys = []
            except:
                info_keys = []

        if self.debug and info_keys:
            print(f"[EvalCallback] Available info keys: {info_keys[:20]}")

        # Extract omega_em (available in both modes)
        if 'omega_em' in info:
            try:
                value = info['omega_em'] if hasattr(info, '__getitem__') else getattr(info, 'omega_em')
                if torch.is_tensor(value):
                    if value.numel() == 1:
                        metrics['omega_em'] = float(value.item())
                    else:
                        metrics['omega_em'] = float(value.flatten()[0].item())
                else:
                    metrics['omega_em'] = float(value)
            except Exception as e:
                if self.debug:
                    print(f"[EvalCallback] Error extracting omega_em: {e}")

        # Extract spectrum_conflict_rate (available in both modes)
        if 'spectrum_conflict_rate' in info:
            try:
                value = info['spectrum_conflict_rate'] if hasattr(info, '__getitem__') else getattr(info,
                                                                                                     'spectrum_conflict_rate')
                if torch.is_tensor(value):
                    if value.numel() == 1:
                        metrics['spectrum_conflict_rate'] = float(value.item())
                    else:
                        metrics['spectrum_conflict_rate'] = float(value.flatten()[0].item())
                else:
                    metrics['spectrum_conflict_rate'] = float(value)
            except Exception as e:
                if self.debug:
                    print(f"[EvalCallback] Error extracting spectrum_conflict_rate: {e}")

        # For evaluation mode: extract detailed metrics
        if is_evaluation:
            # Process communication quality statistics
            if 'comm_quality_send' in info and 'comm_quality_recv' in info:
                try:
                    send_matrix = info['comm_quality_send']
                    recv_matrix = info['comm_quality_recv']

                    if torch.is_tensor(send_matrix):
                        send_matrix = send_matrix.cpu().numpy()
                    if torch.is_tensor(recv_matrix):
                        recv_matrix = recv_matrix.cpu().numpy()

                    if len(send_matrix.shape) == 3:
                        send_matrix = send_matrix[0]
                    if len(recv_matrix.shape) == 3:
                        recv_matrix = recv_matrix[0]

                    send_nonzero = send_matrix[send_matrix > 0]
                    recv_nonzero = recv_matrix[recv_matrix > 0]

                    metrics['avg_comm_quality_send'] = float(np.mean(send_nonzero)) if len(send_nonzero) > 0 else 0.0
                    metrics['avg_comm_quality_recv'] = float(np.mean(recv_nonzero)) if len(recv_nonzero) > 0 else 0.0
                    metrics['num_active_links'] = int(len(send_nonzero))

                except Exception as e:
                    if self.debug:
                        print(f"[EvalCallback] Error processing comm quality: {e}")

            # Process detection matrices statistics
            if 'friendly_detection_matrix' in info:
                try:
                    friendly_det_matrix = info['friendly_detection_matrix']

                    if torch.is_tensor(friendly_det_matrix):
                        friendly_det_matrix = friendly_det_matrix.cpu().numpy()

                    if len(friendly_det_matrix.shape) == 3:
                        friendly_det_matrix = friendly_det_matrix[0]

                    total_detections = np.sum(friendly_det_matrix)
                    metrics['friendly_total_detections'] = int(total_detections)
                    metrics['friendly_detecting_agents'] = int(np.sum(np.any(friendly_det_matrix > 0, axis=1)))
                    metrics['friendly_detected_enemies'] = int(np.sum(np.any(friendly_det_matrix > 0, axis=0)))

                except Exception as e:
                    if self.debug:
                        print(f"[EvalCallback] Error processing friendly detection matrix: {e}")

            if 'enemy_detection_matrix' in info:
                try:
                    enemy_det_matrix = info['enemy_detection_matrix']

                    if torch.is_tensor(enemy_det_matrix):
                        enemy_det_matrix = enemy_det_matrix.cpu().numpy()

                    if len(enemy_det_matrix.shape) == 3:
                        enemy_det_matrix = enemy_det_matrix[0]

                    total_detections = np.sum(enemy_det_matrix)
                    metrics['enemy_total_detections'] = int(total_detections)
                    metrics['enemy_detecting_units'] = int(np.sum(np.any(enemy_det_matrix > 0, axis=1)))
                    metrics['enemy_detected_agents'] = int(np.sum(np.any(enemy_det_matrix > 0, axis=0)))

                except Exception as e:
                    if self.debug:
                        print(f"[EvalCallback] Error processing enemy detection matrix: {e}")

        else:
            # For training mode: extract simplified metrics
            if 'cmd_to_normal_quality' in info:
                try:
                    value = info['cmd_to_normal_quality']
                    if torch.is_tensor(value):
                        metrics['cmd_to_normal_quality'] = float(value.item())
                    else:
                        metrics['cmd_to_normal_quality'] = float(value)
                except Exception as e:
                    if self.debug:
                        print(f"[EvalCallback] Error extracting cmd_to_normal_quality: {e}")

            if 'normal_to_cmd_quality' in info:
                try:
                    value = info['normal_to_cmd_quality']
                    if torch.is_tensor(value):
                        metrics['normal_to_cmd_quality'] = float(value.item())
                    else:
                        metrics['normal_to_cmd_quality'] = float(value)
                except Exception as e:
                    if self.debug:
                        print(f"[EvalCallback] Error extracting normal_to_cmd_quality: {e}")

        return metrics

    def _extract_and_save_detailed_data(self, info: Dict, step: int, episode: int, is_evaluation=True):
        """Extract and save detailed data to respective lists"""

        eval_or_train_num = self.evaluation_count if is_evaluation else self.training_step

        # Extract and save omega_em time series data (both modes)
        if 'omega_em' in info:
            try:
                omega_value = info['omega_em']
                if torch.is_tensor(omega_value):
                    if omega_value.numel() == 1:
                        omega_value = float(omega_value.item())
                    else:
                        omega_value = float(omega_value.flatten()[0].item())
                else:
                    omega_value = float(omega_value)

                self.omega_em_data.append({
                    'evaluation_num' if is_evaluation else 'training_step': eval_or_train_num,
                    'episode': episode,
                    'step': step,
                    'omega_em': omega_value
                })

                if step < 3 and self.debug:
                    print(f"[EvalCallback] Added omega_em to data: {omega_value}")
            except Exception as e:
                if step < 3 and self.debug:
                    print(f"[EvalCallback] Error processing omega_em: {e}")

        # Extract and save spectrum_conflict_rate time series data (both modes)
        if 'spectrum_conflict_rate' in info:
            try:
                conflict_value = info['spectrum_conflict_rate']
                if torch.is_tensor(conflict_value):
                    if conflict_value.numel() == 1:
                        conflict_value = float(conflict_value.item())
                    else:
                        conflict_value = float(conflict_value.flatten()[0].item())
                else:
                    conflict_value = float(conflict_value)

                self.spectrum_conflict_data.append({
                    'evaluation_num' if is_evaluation else 'training_step': eval_or_train_num,
                    'episode': episode,
                    'step': step,
                    'spectrum_conflict_rate': conflict_value
                })

                if step < 3 and self.debug:
                    print(f"[EvalCallback] Added spectrum_conflict_rate to data: {conflict_value}")
            except Exception as e:
                if step < 3 and self.debug:
                    print(f"[EvalCallback] Error processing spectrum_conflict_rate: {e}")

        # For evaluation mode only: extract detailed tensor data
        if is_evaluation:
            # Process communication quality matrices
            if 'comm_quality_send' in info:
                try:
                    send_matrix = info['comm_quality_send']

                    if torch.is_tensor(send_matrix):
                        send_matrix = send_matrix.cpu().numpy()

                    if len(send_matrix.shape) == 3:
                        send_matrix = send_matrix[0]

                    for i in range(send_matrix.shape[0]):
                        for j in range(send_matrix.shape[1]):
                            self.comm_quality_send_data.append({
                                'evaluation_num': eval_or_train_num,
                                'episode': episode,
                                'step': step,
                                'agent_i': i,
                                'agent_j': j,
                                'quality': float(send_matrix[i, j])
                            })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing comm_quality_send: {e}")

            if 'comm_quality_recv' in info:
                try:
                    recv_matrix = info['comm_quality_recv']

                    if torch.is_tensor(recv_matrix):
                        recv_matrix = recv_matrix.cpu().numpy()

                    if len(recv_matrix.shape) == 3:
                        recv_matrix = recv_matrix[0]

                    for i in range(recv_matrix.shape[0]):
                        for j in range(recv_matrix.shape[1]):
                            self.comm_quality_recv_data.append({
                                'evaluation_num': eval_or_train_num,
                                'episode': episode,
                                'step': step,
                                'agent_i': i,
                                'agent_j': j,
                                'quality': float(recv_matrix[i, j])
                            })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing comm_quality_recv: {e}")

            # Process friendly detection matrix
            if 'friendly_detection_matrix' in info:
                try:
                    friendly_det_matrix = info['friendly_detection_matrix']

                    if torch.is_tensor(friendly_det_matrix):
                        friendly_det_matrix = friendly_det_matrix.cpu().numpy()

                    if len(friendly_det_matrix.shape) == 3:
                        friendly_det_matrix = friendly_det_matrix[0]

                    for i in range(friendly_det_matrix.shape[0]):
                        for j in range(friendly_det_matrix.shape[1]):
                            self.friendly_detection_data.append({
                                'evaluation_num': eval_or_train_num,
                                'episode': episode,
                                'step': step,
                                'detector_id': i,
                                'target_id': j,
                                'detected': int(friendly_det_matrix[i, j])
                            })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing friendly_detection_matrix: {e}")

            # Process enemy detection matrix
            if 'enemy_detection_matrix' in info:
                try:
                    enemy_det_matrix = info['enemy_detection_matrix']

                    if torch.is_tensor(enemy_det_matrix):
                        enemy_det_matrix = enemy_det_matrix.cpu().numpy()

                    if len(enemy_det_matrix.shape) == 3:
                        enemy_det_matrix = enemy_det_matrix[0]

                    for i in range(enemy_det_matrix.shape[0]):
                        for j in range(enemy_det_matrix.shape[1]):
                            self.enemy_detection_data.append({
                                'evaluation_num': eval_or_train_num,
                                'episode': episode,
                                'step': step,
                                'detector_id': i,
                                'target_id': j,
                                'detected': int(enemy_det_matrix[i, j])
                            })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing enemy_detection_matrix: {e}")

            # Process spectrum usage data
            if 'spectrum_encoded' in info:
                try:
                    spectrum_data = info['spectrum_encoded']
                    if torch.is_tensor(spectrum_data):
                        spectrum_data = spectrum_data.cpu().numpy()

                    if len(spectrum_data.shape) == 3:
                        spectrum_data = spectrum_data[0]

                    if len(spectrum_data.shape) == 2:
                        for i in range(spectrum_data.shape[0]):
                            entity_type_val = float(spectrum_data[i, 0])
                            if entity_type_val > 0:
                                self.spectrum_usage_data.append({
                                    'evaluation_num': eval_or_train_num,
                                    'episode': episode,
                                    'step': step,
                                    'entity_type': int(entity_type_val),
                                    'entity_id': int(float(spectrum_data[i, 1])),
                                    'spectrum_type': int(float(spectrum_data[i, 2])),
                                    'freq_low': float(spectrum_data[i, 3]),
                                    'freq_high': float(spectrum_data[i, 4])
                                })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing spectrum_encoded: {e}")

            # Extract and save friendly positions
            if 'friendly_positions' in info:
                try:
                    positions = info['friendly_positions']
                    if torch.is_tensor(positions):
                        positions = positions.cpu().numpy()

                    if len(positions.shape) == 3:
                        positions = positions[0]

                    for i in range(positions.shape[0]):
                        self.friendly_positions_data.append({
                            'evaluation_num': eval_or_train_num,
                            'episode': episode,
                            'step': step,
                            'agent_id': i,
                            'x': float(positions[i, 0]),
                            'y': float(positions[i, 1])
                        })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing friendly_positions: {e}")

            # Extract and save enemy positions
            if 'enemy_positions' in info:
                try:
                    positions = info['enemy_positions']
                    if torch.is_tensor(positions):
                        positions = positions.cpu().numpy()

                    if len(positions.shape) == 3:
                        positions = positions[0]

                    for i in range(positions.shape[0]):
                        self.enemy_positions_data.append({
                            'evaluation_num': eval_or_train_num,
                            'episode': episode,
                            'step': step,
                            'enemy_id': i,
                            'x': float(positions[i, 0]),
                            'y': float(positions[i, 1])
                        })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing enemy_positions: {e}")

        else:
            # For training mode: extract simplified communication quality data
            if 'cmd_to_normal_quality' in info:
                try:
                    value = info['cmd_to_normal_quality']
                    if torch.is_tensor(value):
                        value = float(value.item())
                    else:
                        value = float(value)

                    self.comm_quality_send_data.append({
                        'training_step': eval_or_train_num,
                        'episode': episode,
                        'step': step,
                        'direction': 'cmd_to_normal',
                        'quality': value
                    })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing cmd_to_normal_quality: {e}")

            if 'normal_to_cmd_quality' in info:
                try:
                    value = info['normal_to_cmd_quality']
                    if torch.is_tensor(value):
                        value = float(value.item())
                    else:
                        value = float(value)

                    self.comm_quality_recv_data.append({
                        'training_step': eval_or_train_num,
                        'episode': episode,
                        'step': step,
                        'direction': 'normal_to_cmd',
                        'quality': value
                    })
                except Exception as e:
                    if step < 3 and self.debug:
                        print(f"[EvalCallback] Error processing normal_to_cmd_quality: {e}")

    def _save_to_csv(self):
        """Save data to CSV files"""
        print(f"\n[EvalCallback] Saving data to CSV files...")

        try:
            self.save_dir.mkdir(parents=True, exist_ok=True)

            # Save episode summary data
            if self.episode_data:
                episode_df = pd.DataFrame(self.episode_data)
                episode_df.to_csv(self.episode_csv_path, index=False)
                print(f"[EvalCallback] Saved {len(self.episode_data)} episode records to {self.episode_csv_path}")
            else:
                print(f"[EvalCallback] No episode data to save!")

            # Save omega_em history (both modes)
            if self.omega_em_data:
                omega_df = pd.DataFrame(self.omega_em_data)
                omega_df.to_csv(self.omega_em_csv_path, index=False)
                print(f"[EvalCallback] Saved {len(self.omega_em_data)} omega_em records to {self.omega_em_csv_path}")
            else:
                print(f"[EvalCallback] WARNING: No omega_em data collected!")

            # Save spectrum conflict rate history (both modes)
            if self.spectrum_conflict_data:
                conflict_df = pd.DataFrame(self.spectrum_conflict_data)
                conflict_df.to_csv(self.spectrum_conflict_csv_path, index=False)
                print(
                    f"[EvalCallback] Saved {len(self.spectrum_conflict_data)} spectrum conflict records to {self.spectrum_conflict_csv_path}")
            else:
                print(f"[EvalCallback] WARNING: No spectrum conflict data collected!")

            if self.include_tensor_data:
                # Save communication quality data
                if self.comm_quality_send_data:
                    send_df = pd.DataFrame(self.comm_quality_send_data)
                    send_df.to_csv(self.comm_quality_send_csv_path, index=False)
                    print(
                        f"[EvalCallback] Saved {len(self.comm_quality_send_data)} comm_quality_send records")

                if self.comm_quality_recv_data:
                    recv_df = pd.DataFrame(self.comm_quality_recv_data)
                    recv_df.to_csv(self.comm_quality_recv_csv_path, index=False)
                    print(
                        f"[EvalCallback] Saved {len(self.comm_quality_recv_data)} comm_quality_recv records")

                # Save detection matrices (evaluation mode only)
                if self.friendly_detection_data:
                    friendly_det_df = pd.DataFrame(self.friendly_detection_data)
                    friendly_det_df.to_csv(self.friendly_detection_csv_path, index=False)
                    print(f"[EvalCallback] Saved {len(self.friendly_detection_data)} friendly detection records")

                if self.enemy_detection_data:
                    enemy_det_df = pd.DataFrame(self.enemy_detection_data)
                    enemy_det_df.to_csv(self.enemy_detection_csv_path, index=False)
                    print(f"[EvalCallback] Saved {len(self.enemy_detection_data)} enemy detection records")

                # Save spectrum usage (evaluation mode only)
                if self.spectrum_usage_data:
                    spectrum_df = pd.DataFrame(self.spectrum_usage_data)
                    spectrum_df.to_csv(self.spectrum_usage_csv_path, index=False)
                    print(f"[EvalCallback] Saved {len(self.spectrum_usage_data)} spectrum usage records")

                # Save positions (evaluation mode only)
                if self.friendly_positions_data:
                    friendly_pos_df = pd.DataFrame(self.friendly_positions_data)
                    friendly_pos_df.to_csv(self.friendly_positions_csv_path, index=False)
                    print(f"[EvalCallback] Saved {len(self.friendly_positions_data)} friendly position records")

                if self.enemy_positions_data:
                    enemy_pos_df = pd.DataFrame(self.enemy_positions_data)
                    enemy_pos_df.to_csv(self.enemy_positions_csv_path, index=False)
                    print(f"[EvalCallback] Saved {len(self.enemy_positions_data)} enemy position records")

            # Create completion marker
            test_file = self.save_dir / "evaluation_completed.txt"
            with open(test_file, 'w') as f:
                f.write(f"Evaluation completed at evaluation count: {self.evaluation_count}\n")
                f.write(f"Episodes processed: {len(self.episode_data)}\n")
                f.write(f"Data files created:\n")
                f.write(f"  - Episode metrics: {self.episode_csv_path.name}\n")
                f.write(f"  - Omega EM history: {self.omega_em_csv_path.name}\n")
                f.write(f"  - Spectrum conflict history: {self.spectrum_conflict_csv_path.name}\n")
                if self.include_tensor_data:
                    f.write(f"  - Comm quality send: {self.comm_quality_send_csv_path.name}\n")
                    f.write(f"  - Comm quality recv: {self.comm_quality_recv_csv_path.name}\n")
                    if self.friendly_detection_data:
                        f.write(f"  - Friendly detection matrix: {self.friendly_detection_csv_path.name}\n")
                    if self.enemy_detection_data:
                        f.write(f"  - Enemy detection matrix: {self.enemy_detection_csv_path.name}\n")
                    if self.spectrum_usage_data:
                        f.write(f"  - Spectrum usage: {self.spectrum_usage_csv_path.name}\n")
                    if self.friendly_positions_data:
                        f.write(f"  - Friendly positions: {self.friendly_positions_csv_path.name}\n")
                    if self.enemy_positions_data:
                        f.write(f"  - Enemy positions: {self.enemy_positions_csv_path.name}\n")
            print(f"[EvalCallback] Created completion marker: {test_file}")

        except Exception as e:
            print(f"[EvalCallback] ERROR saving CSV: {e}")
            import traceback
            traceback.print_exc()

    def _print_statistics(self):
        """Print statistics for current evaluation"""
        if not self.episode_data:
            print("[EvalCallback] No episode data to show statistics")
            return

        recent_episodes = [d for d in self.episode_data
                           if d.get('evaluation_num', d.get('training_step', -1)) ==
                           (self.evaluation_count if 'evaluation_num' in self.episode_data[0] else self.training_step)]

        if recent_episodes:
            print(f"\n{'=' * 60}")
            print(f"Evaluation {self.evaluation_count} Statistics:")
            print(f"{'=' * 60}")

            print(f"Episodes processed: {len(recent_episodes)}")
            if self.skip_first_episode:
                print(f"(First episode skipped)")

            # Check if evaluation mode or training mode
            is_evaluation = 'evaluation_num' in recent_episodes[0]

            if is_evaluation:
                key_metrics = [
                    'omega_em_mean',
                    'spectrum_conflict_rate_mean',
                    'friendly_total_detections_mean',
                    'friendly_detecting_agents_mean',
                    'friendly_detected_enemies_mean',
                    'enemy_total_detections_mean',
                    'enemy_detecting_units_mean',
                    'enemy_detected_agents_mean',
                    'avg_comm_quality_send_mean',
                    'avg_comm_quality_recv_mean',
                    'num_active_links_mean',
                ]
            else:
                key_metrics = [
                    'omega_em_mean',
                    'spectrum_conflict_rate_mean',
                    'cmd_to_normal_quality_mean',
                    'normal_to_cmd_quality_mean',
                ]

            for metric in key_metrics:
                if metric in recent_episodes[0]:
                    values = [ep.get(metric, 0) for ep in recent_episodes]
                    mean_val = np.mean(values)
                    std_val = np.std(values)
                    print(f"{metric}: {mean_val:.4f} (±{std_val:.4f})")

            if self.include_tensor_data:
                print(f"\nDetailed Data Records:")
                print(f"  - Omega EM History: {len(self.omega_em_data)}")
                print(f"  - Spectrum Conflict History: {len(self.spectrum_conflict_data)}")
                print(f"  - Communication Quality Send: {len(self.comm_quality_send_data)}")
                print(f"  - Communication Quality Recv: {len(self.comm_quality_recv_data)}")

                if is_evaluation:
                    print(f"  - Friendly Detection Records: {len(self.friendly_detection_data)}")
                    print(f"  - Enemy Detection Records: {len(self.enemy_detection_data)}")
                    print(f"  - Spectrum Usage: {len(self.spectrum_usage_data)}")
                    print(f"  - Friendly Positions: {len(self.friendly_positions_data)}")
                    print(f"  - Enemy Positions: {len(self.enemy_positions_data)}")

            print(f"{'=' * 60}\n")

    def get_summary_statistics(self) -> Dict[str, Any]:
        """Get summary statistics"""
        if not self.episode_data:
            return {
                'error': 'No episode data collected',
                'total_evaluations': self.evaluation_count
            }

        df = pd.DataFrame(self.episode_data)

        summary = {
            'total_evaluations': self.evaluation_count,
            'total_episodes': len(self.episode_data),
            'episodes_skipped': 1 if self.skip_first_episode else 0,
            'metrics': {}
        }

        metric_columns = [col for col in df.columns if col.endswith('_mean')]

        for col in metric_columns:
            metric_name = col.replace('_mean', '')
            if col in df.columns:
                summary['metrics'][metric_name] = {
                    'overall_mean': float(df[col].mean()),
                    'overall_std': float(df[col].std()),
                    'overall_min': float(df[col].min()),
                    'overall_max': float(df[col].max())
                }

        if self.include_tensor_data:
            summary['detailed_data'] = {
                'total_omega_em_records': len(self.omega_em_data),
                'total_spectrum_conflict_records': len(self.spectrum_conflict_data),
                'total_comm_quality_send_records': len(self.comm_quality_send_data),
                'total_comm_quality_recv_records': len(self.comm_quality_recv_data),
                'total_friendly_detection_records': len(self.friendly_detection_data),
                'total_enemy_detection_records': len(self.enemy_detection_data),
                'total_spectrum_usage_records': len(self.spectrum_usage_data),
                'total_friendly_position_records': len(self.friendly_positions_data),
                'total_enemy_position_records': len(self.enemy_positions_data),
            }

        return summary
