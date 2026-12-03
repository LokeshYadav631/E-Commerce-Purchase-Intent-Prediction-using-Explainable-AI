# AWS Deployment Guide (ECR + ECS Fargate or EC2)

No live cloud spend is needed to pass the project; these steps are ready to run when you want a public URL.
All values come from `.env` (copy `.env.example`), so nothing account-specific is hard-coded.

## 0. Prerequisites
- AWS CLI v2 configured (`aws configure`) with permission for ECR, ECS, IAM and CloudWatch Logs.
- Docker Desktop running.
- Artifacts already trained: `python run_pipeline.py` (the image copies `models/` and `reports/`).

## 1. Build and push the image to ECR
```bash
export AWS_REGION=ap-south-1
export AWS_ACCOUNT_ID=123456789012
export ECR_REPOSITORY=purchase-intent-xai
export IMAGE=$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:latest

aws ecr create-repository --repository-name $ECR_REPOSITORY --region $AWS_REGION
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com
docker build -t $ECR_REPOSITORY .
docker tag $ECR_REPOSITORY:latest $IMAGE
docker push $IMAGE
```

## 2a. Option A - ECS Fargate (managed, recommended)
1. Create a cluster: `aws ecs create-cluster --cluster-name purchase-intent`.
2. Register one task definition with **two containers** from the same image:
   - `api`: command `uvicorn api.main:app --host 0.0.0.0 --port 8000`, port 8000, health check `curl -sf http://localhost:8000/health`.
   - `dashboard`: command `streamlit run dashboard/app.py --server.headless true --server.port 8501 --server.address 0.0.0.0`, port 8501.
   - CPU 1 vCPU / memory 2 GB is enough (SHAP + CatBoost are the heaviest parts).
   - Log driver `awslogs` -> CloudWatch log group `/ecs/purchase-intent`.
3. Create a service (desired count 1) in a public subnet, or behind an Application Load Balancer with
   target groups for 8000 (`/health`) and 8501.
4. Security group: allow inbound 8000/8501 (or 80/443 on the ALB only).

## 2b. Option B - single EC2 instance (cheapest)
```bash
# On an Amazon Linux 2023 t3.small with Docker + docker compose installed
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com
docker pull $IMAGE && docker tag $IMAGE purchase-intent-xai:latest
docker compose up -d   # uses the same docker-compose.yml and .env
```
Open ports 8000 and 8501 in the instance security group.

## 3. MLflow on AWS (optional)
Point training at a shared tracking server by setting `MLFLOW_TRACKING_URI` in `.env`
(for example an MLflow server on EC2 with an S3 artifact store). `src/tracking.py` reads it automatically.

## 4. Rollback
Every `run_pipeline.py` run registers a new version of `PurchaseIntentModel` in MLflow. To roll back,
load the earlier version (`mlflow.sklearn.load_model("models:/PurchaseIntentModel/<version>")`),
save it to `models/best_model.joblib`, rebuild and push the image, and redeploy the ECS service
(`aws ecs update-service --cluster purchase-intent --service <name> --force-new-deployment`).

## 5. Cost control
Stop the ECS service (desired count 0) or the EC2 instance when not demoing; delete the ECR images
and the CloudWatch log group when finished.
