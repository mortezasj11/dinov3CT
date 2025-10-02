import os, sys, subprocess, argparse, logging
sys.path.append( "/rsrch1/ip/msalehjahromi/codes/dinov3-main-v2")
os.environ['PYTHONPATH'] = "/rsrch1/ip/msalehjahromi/codes/dinov3-main-v2"

# Configure logging properly
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('/rsrch1/ip/msalehjahromi/codes/dinov3-main-v2/dinov3/k8s-run/check_versions.log')
    ]
)

def parse_args():
    parser = argparse.ArgumentParser(description='DINOv3 Training Script')
    parser.add_argument('--nproc_per_node', type=int, default=1, 
                       help='Number of processes per node')
    parser.add_argument('--output_dir', type=str, 
                       help='Output directory for training')
    return parser.parse_args()


def run_training(nproc_per_node, output_dir=None):
    # Use provided output_dir or fall back to environment variable
    if output_dir is None:
        output_dir = os.environ.get('OUTPUT_DIR', '/rsrch1/ip/msalehjahromi/codes/dinov3-main-v2/output_dir/gpu2_testtt')
    
    command = [
        "torchrun",
        "--nnodes", "1",
        "--nproc_per_node", str(nproc_per_node),
        "--rdzv_backend", "c10d",
        "--rdzv_endpoint", f"{os.environ.get('MASTER_ADDR','127.0.0.1')}:{os.environ.get('MASTER_PORT','29500')}",
        "/rsrch1/ip/msalehjahromi/codes/dinov3-main-v2/dinov3/train/train.py",
        "--config-file", "/rsrch1/ip/msalehjahromi/codes/dinov3-main-v2/dinov3/configs/ssl_default_config.yaml",
        "--output-dir", str(output_dir),
    ]
    logging.info("Executing: %s", " ".join(command))
    subprocess.run(command, check=True, cwd="/rsrch1/ip/msalehjahromi/codes/dinov3-main-v2")

if __name__=="__main__":
    args = parse_args()
    run_training(args.nproc_per_node, args.output_dir) 
