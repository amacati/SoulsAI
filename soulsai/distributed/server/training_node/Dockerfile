FROM python:3.14-slim
WORKDIR /home
# Cache requirements install
COPY soulsai/distributed/server/training_node/requirements.txt /home/requirements.txt
RUN pip install -r /home/requirements.txt
RUN rm /home/requirements.txt
COPY . /home/SoulsAI
# Remove all secret files from the container
RUN find /home/SoulsAI -type f -name '*.secret' -delete
RUN apt update
RUN apt install git -y
WORKDIR /home/SoulsAI
RUN pip install -e .
ENTRYPOINT ["python", "soulsai/distributed/server/training_node/launch.py"]