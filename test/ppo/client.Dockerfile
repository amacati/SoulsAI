FROM python:3.14-slim
RUN apt-get update
# Box2D has no wheel for Python 3.14 and is built from source
RUN apt-get install build-essential swig -y
WORKDIR /home
# Cache requirements install
COPY test/ppo/requirements.txt /home/requirements.txt
RUN pip install -r /home/requirements.txt
RUN rm /home/requirements.txt
COPY . /home/SoulsAI
# Remove all secret files from the container
RUN find /home/SoulsAI -type f -name '*.secret' -delete
WORKDIR /home/SoulsAI
RUN pip install -e .

ENTRYPOINT ["python", "test/ppo/launch_client.py"]