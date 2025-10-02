



job-runner.sh multiple_GPUs.yaml

kubectl delete job  -n yn-gpu-workload msalehjahromi-dinov3-6gpu-48b
kubectl delete job  -n yn-gpu-workload msalehjahromi-dinov3-8gpu-48b
kubectl delete job  -n yn-gpu-workload msalehjahromi-dinov3-1gpu64b-v2

JOB=msalehjahromi-dinov3-3gpus-64b
### kubectl get job $JOB

        NAME                            COMPLETIONS   DURATION   AGE
        msalehjahromi-dinov3-8gpu-48b   0/1                      8m32s

### kubectl describe job $JOB
        Args:
        --nproc_per_node=8
        Limits:
        cpu:             192
        memory:          1600Gi
        nvidia.com/gpu:  8
        Requests:
        cpu:             192
        memory:          1600Gi
        nvidia.com/gpu:  8

kubectl get pods -n yn-gpu-workload -l k8s-user=msalehjahromi

kubectl get pods -n yn-gpu-workload -l k8s-user=msalehjahromi --chunk-size=0


### That list shows Jobs with 0 active / 0 succeeded / 0 failed, which means the controller never created a Pod object for them.
show all:
NS=yn-gpu-workload
kubectl get jobs -n "$NS" -l k8s-user=msalehjahromi -o json \
| jq -r '.items[]
  | select((.status.active//0)==0 and (.status.succeeded//0)==0 and (.status.failed//0)==0)
  | .metadata.name'

msalehjahromi-dinov3-2gpu-testtt
msalehjahromi-dinov3-2gpu64b-v1
msalehjahromi-dinov3-2gpu64b-v2
msalehjahromi-dinov3-6gpu-64b
msalehjahromi-dinov3-8gpu-48b2
msalehjahromi-dinov3-8gpu-48b2-1


kubectl delete job  -n yn-gpu-workload msalehjahromi-dinov3-3gpus-64b-v2




## Check YOUR current GPU usage (not the whole namespace)
NS=yn-gpu-workload
kubectl get pods -n "$NS" -l k8s-user=msalehjahromi -o json --chunk-size=0 \
| jq '[.items[]
      | select(.status.phase!="Succeeded" and .status.phase!="Failed")
      | (.spec.containers[]?.resources.requests["nvidia.com/gpu"] // "0" | tonumber)
     ] | add'

kubectl apply -n yn-gpu-workload -f multiple_GPUs.yaml --dry-run=server -o yaml | less -R
