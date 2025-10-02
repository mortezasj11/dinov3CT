job-runner.sh multiple_GPUs.yaml

kubectl delete job msalehjahromi-torchrun7-tt -n yn-gpu-workload



docker build -t dinov3:msalehjahromi .

docker tag dinov3:msalehjahromi hpcharbor.mdanderson.edu/funct/dinov3:msalehjahromi

docker pull hpcharbor.mdanderson.edu/funct/dinov3:msalehjahromi
docker pull hpcharbor.mdanderson.edu/funct/dinov3@sha256:719eaa5b9e433d3bb070720d215865a92a26263af058b57efb8311c125c64e0e