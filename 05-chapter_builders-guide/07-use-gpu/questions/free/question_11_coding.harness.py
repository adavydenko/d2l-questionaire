# HARNESS for: question_11_coding.md (same folder)
# QUESTION-SHA256: af0a9f81369550c2a7b9eb7a4e74aa7fe6c154c113272a2938e327895967e1eb
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 05-chapter_builders-guide/07-use-gpu/questions/free/question_11_coding.md

Testable claims:
1. Task 1 fixed code runs without errors on CPU-only machine and prints epoch-level loss
2. Task 2 optimized code runs without errors using DataLoader
3. Task 3 RobustTrainer runs without errors (references OptimizedSimpleNet from Task 2)
4. Task 4 MonitoredTrainer runs without errors (references Task 2 and Task 3 classes)

No specific numeric output values are claimed in the answer key - only that the code
runs correctly and produces training output.
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import time
import psutil
import gc
import threading
import logging
import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List

torch.manual_seed(42)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# TASK 1: Bug Fixing (Basic)
# ============================================================

class SimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.layer2(x)
        return x

def try_gpu(i=0):
    """Return gpu(i) if exists, otherwise return cpu()."""
    if torch.cuda.device_count() >= i + 1:
        return torch.device(f'cuda:{i}')
    return torch.device('cpu')

def fixed_training_loop():
    # Get appropriate device
    device = try_gpu()
    print(f"[Task 1] Using device: {device}")

    # Initialize model and data
    model = SimpleNet(784, 128, 10).to(device)
    data = torch.randn(1000, 784, device=device)
    targets = torch.randint(0, 10, (1000,), device=device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # Training loop - reduced epochs for speed
    for epoch in range(2):  # original 5, reduced for CI speed
        epoch_loss = 0.0
        num_batches = 0

        for i in range(0, len(data), 32):
            batch_data = data[i:i+32]
            batch_targets = targets[i:i+32]

            outputs = model(batch_data)
            loss = criterion(outputs, batch_targets)

            epoch_loss += loss.item()
            num_batches += 1

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        avg_loss = epoch_loss / num_batches
        print(f"[Task 1] Epoch {epoch + 1}, Average Loss: {avg_loss:.4f}")

    return model

# ============================================================
# TASK 2: Performance Optimization (Medium)
# ============================================================

class OptimizedSimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.layers(x)

def optimized_training_loop():
    device = try_gpu()
    print(f"[Task 2] Using device: {device}")

    model = OptimizedSimpleNet(784, 128, 10).to(device)

    data = torch.randn(1000, 784)
    targets = torch.randint(0, 10, (1000,))
    dataset = TensorDataset(data, targets)

    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        pin_memory=True if device.type == 'cuda' else False,
        num_workers=0  # 0 to avoid multiprocessing issues in harness
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    model.train()
    for epoch in range(2):  # original 5, reduced for CI speed
        epoch_loss = 0.0
        num_batches = 0

        for batch_data, batch_targets in dataloader:
            batch_data = batch_data.to(device, non_blocking=True)
            batch_targets = batch_targets.to(device, non_blocking=True)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(batch_data)
                    loss = criterion(outputs, batch_targets)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(batch_data)
                loss = criterion(outputs, batch_targets)
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        print(f"[Task 2] Epoch {epoch + 1}, Average Loss: {avg_loss:.4f}")

    return model

# ============================================================
# TASK 3: Error Handling (Hard)
# ============================================================

class RobustTrainer:
    def __init__(self, model_class, model_args, initial_batch_size=32):
        self.model_class = model_class
        self.model_args = model_args
        self.initial_batch_size = initial_batch_size
        self.current_batch_size = initial_batch_size
        self.device = self._select_best_device()
        self.model = None

    def _select_best_device(self):
        """Select the best available device with error handling."""
        try:
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory
                logger.info(f"GPU available with {gpu_memory // 1e9:.1f}GB memory")
                return torch.device('cuda:0')
            else:
                logger.warning("CUDA not available, falling back to CPU")
                return torch.device('cpu')
        except Exception as e:
            logger.error(f"Error selecting device: {e}")
            return torch.device('cpu')

    @contextmanager
    def gpu_memory_monitor(self):
        """Context manager to monitor GPU memory usage."""
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            initial_memory = torch.cuda.memory_allocated()
            logger.info(f"Initial GPU memory: {initial_memory // 1e6:.1f}MB")

        try:
            yield
        finally:
            if self.device.type == 'cuda':
                final_memory = torch.cuda.memory_allocated()
                logger.info(f"Final GPU memory: {final_memory // 1e6:.1f}MB")
                torch.cuda.empty_cache()

    def _adaptive_batch_size(self, error_msg):
        """Reduce batch size when encountering memory errors."""
        if "out of memory" in str(error_msg).lower():
            self.current_batch_size = max(1, self.current_batch_size // 2)
            logger.warning(f"Reducing batch size to {self.current_batch_size}")
            return True
        return False

    def _initialize_model(self):
        """Initialize model with error handling."""
        try:
            self.model = self.model_class(*self.model_args).to(self.device)
            logger.info(f"Model initialized on {self.device}")
            return True
        except RuntimeError as e:
            if "out of memory" in str(e):
                logger.error("GPU out of memory during model initialization")
                if self.device.type == 'cuda':
                    logger.info("Falling back to CPU")
                    self.device = torch.device('cpu')
                    self.model = self.model_class(*self.model_args).to(self.device)
                    return True
            logger.error(f"Failed to initialize model: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error during model initialization: {e}")
            return False

    def robust_training_loop(self, data, targets, epochs=5):
        """Robust training loop with comprehensive error handling."""
        if not self._initialize_model():
            raise RuntimeError("Failed to initialize model")

        max_retries = 3
        retry_count = 0

        while retry_count < max_retries:
            try:
                with self.gpu_memory_monitor():
                    return self._train_with_current_config(data, targets, epochs)

            except RuntimeError as e:
                if self._adaptive_batch_size(e):
                    retry_count += 1
                    logger.info(f"Retrying with batch size {self.current_batch_size} (attempt {retry_count})")
                    continue
                else:
                    logger.error(f"Non-recoverable runtime error: {e}")
                    raise

            except torch.cuda.OutOfMemoryError as e:
                if self._adaptive_batch_size(e):
                    retry_count += 1
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue
                else:
                    logger.error("Unable to recover from GPU memory error")
                    raise

            except Exception as e:
                logger.error(f"Unexpected error during training: {e}")
                raise

        raise RuntimeError(f"Training failed after {max_retries} attempts")

    def _train_with_current_config(self, data, targets, epochs):
        """Execute training with current configuration."""
        dataset = TensorDataset(data, targets)
        dataloader = DataLoader(
            dataset,
            batch_size=self.current_batch_size,
            shuffle=True,
            pin_memory=True if self.device.type == 'cuda' else False,
            num_workers=0
        )

        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            num_batches = 0

            for batch_data, batch_targets in dataloader:
                try:
                    batch_data = batch_data.to(self.device, non_blocking=True)
                    batch_targets = batch_targets.to(self.device, non_blocking=True)

                    optimizer.zero_grad()
                    outputs = self.model(batch_data)
                    loss = criterion(outputs, batch_targets)
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()
                    num_batches += 1

                except RuntimeError as e:
                    if "out of memory" in str(e):
                        logger.error(f"OOM error in batch processing: {e}")
                        raise torch.cuda.OutOfMemoryError(str(e))
                    else:
                        raise

            avg_loss = epoch_loss / num_batches if num_batches > 0 else float('inf')
            logger.info(f"[Task 3] Epoch {epoch + 1}, Average Loss: {avg_loss:.4f}, Batch Size: {self.current_batch_size}")

        return self.model

def error_handled_training():
    """Main training function with error handling."""
    try:
        data = torch.randn(1000, 784)
        targets = torch.randint(0, 10, (1000,))

        trainer = RobustTrainer(OptimizedSimpleNet, (784, 128, 10))

        model = trainer.robust_training_loop(data, targets, epochs=2)  # reduced epochs

        logger.info("[Task 3] Training completed successfully")
        return model

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

# ============================================================
# TASK 4: Monitoring System (Hard)
# ============================================================

@dataclass
class PerformanceMetrics:
    timestamp: float
    epoch: int
    batch: int
    loss: float
    gpu_memory_used: float
    gpu_memory_total: float
    gpu_utilization: float
    cpu_utilization: float
    training_time: float
    throughput: float  # samples per second

class GPUMonitor:
    def __init__(self, device, monitoring_interval=5.0):
        self.device = device
        self.monitoring_interval = monitoring_interval
        self.monitoring = False
        self.monitor_thread = None
        self.metrics_history: List[Dict] = []

    def start_monitoring(self):
        """Start GPU monitoring in background thread."""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        logger.info("GPU monitoring started")

    def stop_monitoring(self):
        """Stop GPU monitoring."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        logger.info("GPU monitoring stopped")

    def _monitor_loop(self):
        """Background monitoring loop."""
        while self.monitoring:
            try:
                metrics = self._collect_metrics()
                self.metrics_history.append(metrics)
                time.sleep(self.monitoring_interval)
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")

    def _collect_metrics(self):
        """Collect current system metrics."""
        metrics = {
            'timestamp': time.time(),
            'cpu_utilization': psutil.cpu_percent(),
            'cpu_memory_percent': psutil.virtual_memory().percent
        }

        if self.device.type == 'cuda':
            try:
                gpu_memory_used = torch.cuda.memory_allocated(self.device)
                gpu_memory_total = torch.cuda.get_device_properties(self.device).total_memory

                metrics.update({
                    'gpu_memory_used_mb': gpu_memory_used / 1e6,
                    'gpu_memory_total_mb': gpu_memory_total / 1e6,
                    'gpu_memory_percent': (gpu_memory_used / gpu_memory_total) * 100,
                    'gpu_memory_cached_mb': torch.cuda.memory_reserved(self.device) / 1e6
                })
            except Exception as e:
                logger.warning(f"Could not collect GPU metrics: {e}")

        return metrics

    def get_summary_report(self):
        """Generate summary report of monitoring data."""
        if not self.metrics_history:
            return "No monitoring data available"

        avg_cpu = sum(m['cpu_utilization'] for m in self.metrics_history) / len(self.metrics_history)

        report = f"\n=== GPU Monitoring Summary ===\n"
        report += f"Monitoring duration: {len(self.metrics_history)} samples\n"
        report += f"Average CPU utilization: {avg_cpu:.1f}%\n"

        if self.device.type == 'cuda' and any('gpu_memory_percent' in m for m in self.metrics_history):
            gpu_metrics = [m for m in self.metrics_history if 'gpu_memory_percent' in m]
            avg_gpu_memory = sum(m['gpu_memory_percent'] for m in gpu_metrics) / len(gpu_metrics)
            max_gpu_memory = max(m['gpu_memory_percent'] for m in gpu_metrics)

            report += f"Average GPU memory usage: {avg_gpu_memory:.1f}%\n"
            report += f"Peak GPU memory usage: {max_gpu_memory:.1f}%\n"

        return report

class MonitoredTrainer(RobustTrainer):
    def __init__(self, model_class, model_args, initial_batch_size=32):
        super().__init__(model_class, model_args, initial_batch_size)
        self.monitor = GPUMonitor(self.device)
        self.training_metrics: List[PerformanceMetrics] = []

    def monitored_training_loop(self, data, targets, epochs=5):
        """Training loop with comprehensive monitoring."""
        if not self._initialize_model():
            raise RuntimeError("Failed to initialize model")

        self.monitor.start_monitoring()
        start_time = time.time()

        try:
            dataset = TensorDataset(data, targets)
            dataloader = DataLoader(
                dataset,
                batch_size=self.current_batch_size,
                shuffle=True,
                pin_memory=True if self.device.type == 'cuda' else False
            )

            optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()

            self.model.train()

            for epoch in range(epochs):
                epoch_start_time = time.time()
                epoch_loss = 0.0
                num_batches = 0
                samples_processed = 0

                for batch_idx, (batch_data, batch_targets) in enumerate(dataloader):
                    batch_start_time = time.time()

                    batch_data = batch_data.to(self.device, non_blocking=True)
                    batch_targets = batch_targets.to(self.device, non_blocking=True)

                    optimizer.zero_grad()
                    outputs = self.model(batch_data)
                    loss = criterion(outputs, batch_targets)
                    loss.backward()
                    optimizer.step()

                    batch_time = time.time() - batch_start_time
                    batch_size = batch_data.size(0)
                    throughput = batch_size / batch_time

                    metrics = PerformanceMetrics(
                        timestamp=time.time(),
                        epoch=epoch,
                        batch=batch_idx,
                        loss=loss.item(),
                        gpu_memory_used=torch.cuda.memory_allocated(self.device) / 1e6 if self.device.type == 'cuda' else 0,
                        gpu_memory_total=torch.cuda.get_device_properties(self.device).total_memory / 1e6 if self.device.type == 'cuda' else 0,
                        gpu_utilization=0,
                        cpu_utilization=psutil.cpu_percent(),
                        training_time=batch_time,
                        throughput=throughput
                    )

                    self.training_metrics.append(metrics)

                    epoch_loss += loss.item()
                    num_batches += 1
                    samples_processed += batch_size

                epoch_time = time.time() - epoch_start_time
                avg_loss = epoch_loss / num_batches
                epoch_throughput = samples_processed / epoch_time

                logger.info(f"[Task 4] Epoch {epoch + 1}/{epochs}:")
                logger.info(f"  Average Loss: {avg_loss:.4f}")
                logger.info(f"  Throughput: {epoch_throughput:.1f} samples/sec")
                logger.info(f"  Epoch Time: {epoch_time:.2f}s")

                if self.device.type == 'cuda':
                    gpu_memory_percent = (torch.cuda.memory_allocated(self.device) /
                                        torch.cuda.get_device_properties(self.device).total_memory) * 100
                    logger.info(f"  GPU Memory: {gpu_memory_percent:.1f}%")

            total_time = time.time() - start_time
            logger.info(f"\n[Task 4] Total training time: {total_time:.2f}s")

        finally:
            self.monitor.stop_monitoring()

        return self.model

    def generate_performance_report(self, save_to_file=None):
        """Generate comprehensive performance report."""
        if not self.training_metrics:
            return "No training metrics available"

        losses = [m.loss for m in self.training_metrics]
        throughputs = [m.throughput for m in self.training_metrics]

        report = {
            'training_summary': {
                'total_batches': len(self.training_metrics),
                'average_loss': sum(losses) / len(losses),
                'final_loss': losses[-1],
                'average_throughput': sum(throughputs) / len(throughputs),
                'peak_throughput': max(throughputs),
                'device_used': str(self.device)
            },
            'system_monitoring': self.monitor.get_summary_report(),
            'detailed_metrics': [{
                'timestamp': m.timestamp,
                'epoch': m.epoch,
                'batch': m.batch,
                'loss': m.loss,
                'throughput': m.throughput,
                'gpu_memory_used_mb': m.gpu_memory_used
            } for m in self.training_metrics[-10:]]
        }

        if save_to_file:
            with open(save_to_file, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Performance report saved to {save_to_file}")

        return report

def complete_monitored_training():
    """Complete training pipeline with monitoring."""
    data = torch.randn(1000, 784)
    targets = torch.randint(0, 10, (1000,))

    trainer = MonitoredTrainer(OptimizedSimpleNet, (784, 128, 10))

    model = trainer.monitored_training_loop(data, targets, epochs=2)  # reduced epochs

    # Save to /tmp to avoid cwd writes
    report = trainer.generate_performance_report(save_to_file='/tmp/training_report.json')

    print("\n=== Training Performance Report ===")
    print(f"Device: {report['training_summary']['device_used']}")
    print(f"Average Loss: {report['training_summary']['average_loss']:.4f}")
    print(f"Average Throughput: {report['training_summary']['average_throughput']:.1f} samples/sec")
    print(report['system_monitoring'])

    return model, report


# ============================================================
# MAIN: Run all tasks and verify claims
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CLAIM 1: Task 1 fixed code runs without errors on CPU-only machine")
    print("=" * 60)
    try:
        model1 = fixed_training_loop()
        print("[PASS] Task 1: fixed_training_loop() completed without errors")
        device_used = next(model1.parameters()).device
        print(f"[CLAIM] Model is on device: {device_used}")
        assert str(device_used) == 'cpu', f"Expected cpu, got {device_used}"
        print("[PASS] Model correctly placed on CPU (no GPU available)")
    except Exception as e:
        print(f"[FAIL] Task 1 raised: {type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print("CLAIM 2: Task 2 optimized code runs without errors")
    print("=" * 60)
    try:
        model2 = optimized_training_loop()
        print("[PASS] Task 2: optimized_training_loop() completed without errors")
        device_used = next(model2.parameters()).device
        print(f"[CLAIM] Model is on device: {device_used}")
    except Exception as e:
        print(f"[FAIL] Task 2 raised: {type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print("CLAIM 3: Task 3 RobustTrainer runs without errors")
    print("=" * 60)
    try:
        model3 = error_handled_training()
        print("[PASS] Task 3: error_handled_training() completed without errors")
        device_used = next(model3.parameters()).device
        print(f"[CLAIM] Model is on device: {device_used}")
    except Exception as e:
        print(f"[FAIL] Task 3 raised: {type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print("CLAIM 4: Task 4 MonitoredTrainer runs without errors")
    print("=" * 60)
    try:
        model4, report4 = complete_monitored_training()
        print("[PASS] Task 4: complete_monitored_training() completed without errors")
        print(f"[CLAIM] Report contains 'training_summary': {'training_summary' in report4}")
        assert 'training_summary' in report4
        assert 'total_batches' in report4['training_summary']
        print(f"[CLAIM] Total batches recorded: {report4['training_summary']['total_batches']}")
        print(f"[CLAIM] Device used: {report4['training_summary']['device_used']}")
        assert report4['training_summary']['device_used'] == 'cpu'
        print("[PASS] All report assertions passed")
    except Exception as e:
        print(f"[FAIL] Task 4 raised: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

    print()
    print("=" * 60)
    print("CLAIM 5: try_gpu() returns 'cpu' on a CPU-only machine")
    print("=" * 60)
    result = try_gpu()
    print(f"try_gpu() returned: {result}")
    assert str(result) == 'cpu', f"Expected cpu, got {result}"
    print("[PASS] try_gpu() correctly returns cpu when no CUDA")

    print()
    print("All harness checks complete.")
