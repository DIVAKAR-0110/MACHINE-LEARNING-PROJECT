import numpy as np
import pandas as pd
import os
import torch
import uuid
import hashlib
import threading
import re
import wikipedia
from io import BytesIO
from django.views.decorators.http import require_POST
import torch
from django.contrib.auth.hashers import check_password
from django.utils import timezone
from django.core.files.base import ContentFile, File
from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib import messages
from django.contrib.auth import login, authenticate
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth.models import User
from rest_framework.decorators import api_view
from rest_framework.response import Response

from diffusers import StableDiffusionPipeline
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from sentence_transformers import SentenceTransformer

from .forms import DatasetUploadForm
from .models import DDusers, GeneratedImage, Dataset, NLPModel, ExternalResource
from .training import train_nlp_model
from .dataset_search import DatasetSearch
from .external_resources import google_search, youtube_search

# ----------------- Global models -----------------
gpt2_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")
gpt2_model.eval()

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
ds_search = DatasetSearch()

# Stable Diffusion global holder
pipe = None
device = "cuda" if torch.cuda.is_available() else "cpu"

tasks = {}
generation_progress = {}
from threading import Event





# ----------------- Helper functions -----------------
def build_dataset_index(texts):
    ds_search.build_index(texts)

def generate_gpt2_reply(user_message, max_length=100):
    inputs = gpt2_tokenizer.encode(user_message + gpt2_tokenizer.eos_token, return_tensors="pt")
    outputs = gpt2_model.generate(
        inputs,
        max_length=max_length,
        pad_token_id=gpt2_tokenizer.eos_token_id,
        no_repeat_ngram_size=2,
        do_sample=True,
        top_p=0.9,
        top_k=50
    )
    reply = gpt2_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return reply.strip()


def get_pipeline():
    # Use a local cache or Hugging Face model name\
    # Use torch and automatic mixed precision if GPU available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4",
                                                   torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    pipe = pipe.to(device)
    return pipe


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# ----------------- Dataset Upload -----------------
def upload_dataset(request):
    if request.method == 'POST':
        form = DatasetUploadForm(request.POST, request.FILES)
        if form.is_valid():
            dataset = form.save()
            messages.success(request, f'Dataset "{dataset.name}" uploaded successfully.')

            # Optional: Build fast semantic search index if needed
            df = pd.read_csv(dataset.upload.path)
            if 'text' in df.columns:
                texts = df['text'].astype(str).tolist()
                build_dataset_index(texts)  # only if using in-memory search

            # Step: Immediately train model for uploaded dataset
            train_model(dataset)

            return redirect('upload_dataset')
    else:
        form = DatasetUploadForm()
    datasets = Dataset.objects.all()
    return render(request, 'nlpapp/upload_dataset.html', {'form': form, 'datasets': datasets})


@csrf_exempt
@require_POST
def ask_question(request):
    dataset_id = request.POST.get('dataset_id')
    question = request.POST.get('question', '').strip()
    if not dataset_id or not question:
        return JsonResponse({'error': 'Dataset and question required'}, status=400)

    # Load model corresponding to the dataset
    try:
        dataset = Dataset.objects.get(id=dataset_id)
        nlp_model = NLPModel.objects.filter(name__contains=dataset.name).last()  # get latest trained model
        if not nlp_model:
            return JsonResponse({'error': 'No trained model found for this dataset'}, status=404)

        # Load the model and tokenizer from saved files
        model_file_path = nlp_model.model_file.path
        tokenizer_file_path = nlp_model.tokenizer_file.path

        # Load model and tokenizer (example code, change as needed)
        # Here we assume you use Hugging Face for both
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model = AutoModelForSequenceClassification.from_pretrained(model_file_path)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_file_path)

        inputs = tokenizer(question, return_tensors="pt")
        output = model(**inputs)
        answer = "Your model output here"  # Implement your answer logic

        # For demonstration, you might run a similarity search, generative answer, etc.
        return JsonResponse({'answer': answer})
    except Dataset.DoesNotExist:
        return JsonResponse({'error': 'Dataset not found'}, status=404)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def train_model(dataset):
    """
    Trains a model on the given Dataset instance and saves the model and tokenizer
    files to the NLPModel entry in the database.
    """
    try:
        # Step 1: Fetch your data (assuming CSV/text format)
        dataset_path = dataset.upload.path

        # --- Your actual ML training code goes here ---
        # For demonstration, let's assume the following:
        # - You train a Transformer or similar model
        # - It produces two files: model.bin and tokenizer.txt
        #
        # Let's also assume you have a function called `train_nlp_model_on_path`
        # that returns the model_dir with files in it.
        #
        # Example:
        # model_dir = train_nlp_model_on_path(dataset_path)  # define this
        #
        # Here, you need to actually run your ML pipeline

        # --- Replace the next section with your real training pipeline!
        model_dir = "/path/to/generated/model_dir"  # This should be dynamic!

        model_file_path = os.path.join(model_dir, "pytorch_model.bin")
        tokenizer_file_path = os.path.join(model_dir, "vocab.txt")

        # Step 2: Create NLPModel entry in the database
        nlp_model = NLPModel.objects.create(
            dataset=dataset,
            name=f"Model trained on {dataset.name}",
            description=f"Trained model based on dataset {dataset.name}"
        )

        # Step 3: Save trained files to NLPModel
        with open(model_file_path, "rb") as mf, open(tokenizer_file_path, "rb") as tf:
            nlp_model.model_file.save("pytorch_model.bin", File(mf))
            nlp_model.tokenizer_file.save("vocab.txt", File(tf))
        nlp_model.save()

        return nlp_model  # Optional: return entry for reference/success

    except Exception as e:
        print(f"Training error for dataset '{dataset.name}': {str(e)}")
        return None

# ----------------- Chat API -----------------
@csrf_exempt
@api_view(['POST'])
def chat_api(request):
    try:
        user_message = request.data.get('message', '')
        if not user_message:
            return Response({"error": "Message is required"}, status=400)

        results = ds_search.semantic_search(user_message, top_k=1)
        if results and results[0][1] > 0.6:
            answer, _ = results[0]
            bot_reply = answer
        else:
            bot_reply = generate_gpt2_reply(user_message)

        wiki_summary = ""
        try:
            wiki_summary = wikipedia.summary(user_message, sentences=2)
        except (wikipedia.exceptions.DisambiguationError, wikipedia.exceptions.PageError):
            wiki_summary = ""

        google_results = google_search(user_message)
        youtube_results = youtube_search(user_message)

        for res in google_results:
            ExternalResource.objects.get_or_create(
                resource_type='google',
                query=user_message,
                title=res['title'],
                url=res['link'],
                snippet=res['snippet']
            )
        for vid in youtube_results:
            ExternalResource.objects.get_or_create(
                resource_type='youtube',
                query=user_message,
                title=vid['title'],
                url=vid['url'],
                snippet=vid['description']
            )

        return Response({
            "reply": bot_reply,
            "wiki_summary": wiki_summary,
            "google_results": google_results,
            "youtube_results": youtube_results
        })
    except Exception as e:
        return Response({"error": f"Server Exception: {str(e)}"}, status=500)

def chat_view(request):
    return render(request, 'nlpapp/chat.html')



# ----------------- Image Generation -----------------
def image_generator_view(request, userid):
    user = get_object_or_404(DDusers, id=userid)
    images = GeneratedImage.objects.filter(user=user).order_by("-created_at")
    return render(request, "nlpapp/image_generator.html", {"user": user, "images": images})

def start_generation(request, userid):
    if request.method == "POST":
        user = get_object_or_404(DDusers, id=userid)
        prompt = request.POST.get("prompt").strip()
        img_format = request.POST.get("format", "png")

        if not prompt:
            return JsonResponse({"error": "Prompt required"}, status=400)

        task_id = str(uuid.uuid4())
        stop_event = Event()
        tasks[task_id] = {"user_id": user.id, "format": img_format, "stop_event": stop_event}

        def generate():
            try:
                image_bytes = generate_image_from_prompt(prompt, task_id, stop_event)
                if stop_event.is_set():
                    return  # cancelled
                filename = f"{uuid.uuid4()}.{img_format}"
                gen_img = GeneratedImage.objects.create(user=user, prompt=prompt)
                gen_img.image.save(filename, ContentFile(image_bytes))
                gen_img.save()
            finally:
                tasks.pop(task_id, None)
                generation_progress.pop(task_id, None)

        threading.Thread(target=generate).start()
        return JsonResponse({"task_id": task_id})

@csrf_exempt
def cancel_generation(request):
    if request.method == "POST":
        task_id = request.POST.get("task_id")
        task = tasks.get(task_id)
        if task:
            task["stop_event"].set()
            print("cancelled")
            return JsonResponse({"cancelled": True})
    return JsonResponse({"cancelled": False})



def generate_image_from_prompt(prompt: str, task_id: str, stop_event: Event):
    generation_progress[task_id] = 0
    pipe = get_pipeline()

    def callback(step, timestep, latents):
        if stop_event.is_set():
            raise Exception("Generation cancelled")
        total_steps = 50
        generation_progress[task_id] = int((step + 1) / total_steps * 100)

    try:
        image = pipe(prompt, callback=callback, callback_steps=1).images[0]
    except Exception:
        return None

    generation_progress[task_id] = 100
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.read()


def get_progress(request):
    task_id = request.GET.get("task_id")
    progress = generation_progress.get(task_id, 0)
    return JsonResponse({"progress": progress})

@csrf_exempt
def toggle_favorite(request):
    if request.method == "POST":
        img_id = request.POST.get("img_id")
        img = GeneratedImage.objects.get(id=img_id)
        img.is_favorite = not img.is_favorite
        img.save()
        return JsonResponse({"is_favorite": img.is_favorite})
    return JsonResponse({"error": "Invalid request"}, status=400)

# ----------------- User Management -----------------
def profile_view(request, userid):
    user = get_object_or_404(DDusers, id=userid)
    if request.method == "POST":
        username = request.POST.get("username")
        profile_pic = request.FILES.get("profile_pic")
        if username:
            user.username = username
        if profile_pic:
            user.profile_pic = profile_pic
        user.save()
        return redirect("profile_view", userid=user.id)
    return render(request, "nlpapp/profile.html", {"user": user})

from django.utils import timezone
from django.contrib import messages
from django.contrib.auth.hashers import make_password


def signup_view(request):
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip()
        password1 = request.POST.get('password1', '')
        password2 = request.POST.get('password2', '')
        profile_pic = request.FILES.get('profile_pic')
        errors = []

        # Validate input
        if not re.match("^[a-zA-Z0-9_]+$", username):
            errors.append('Username can only contain letters, numbers, and underscores.')
        if len(username) < 3 or len(username) > 30:
            errors.append('Username must be between 3 and 30 characters.')
        if password1 != password2:
            errors.append('Passwords do not match.')
        if len(password1) < 6:
            errors.append('Password must be at least 6 characters.')
        if not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            errors.append('Enter a valid email address.')
        if DDusers.objects.filter(username=username).exists():
            errors.append('Username already exists.')
        if DDusers.objects.filter(email=email).exists():
            errors.append('Email already registered.')

        if errors:
            return render(request, 'nlpapp/signup.html', {
                'errors': errors,
                'username': username,
                'email': email
            })

        # Create user
        user = DDusers(
            username=username,
            email=email,
            password=make_password(password1),
            created_at=timezone.now(),
        )
        if profile_pic:
            user.profile_pic = profile_pic
        user.save()

        messages.success(request, 'Account created successfully. Please log in!')
        return redirect('login_view')

    return render(request, 'nlpapp/signup.html')


def login_view(request):
    if request.method == 'POST':
        email = request.POST.get('email', '').strip()
        password = request.POST.get('password', '')
        errors = []

        user = DDusers.objects.filter(email=email).first()
        if not user or not check_password(password, user.password):
            errors.append('Invalid email or password.')

        if errors:
            return render(request, 'nlpapp/login.html', {'errors': errors, 'email': email})

        # Store user info in session
        request.session['dduser_id'] = user.id
        request.session['dduser_name'] = user.username
        request.session['dduser_pic'] = user.profile_pic.url if user.profile_pic else ''

        return render(request, "nlpapp/chat.html", {"userid": user.id})

    return render(request, 'nlpapp/login.html')

# ----------------- Static Views -----------------
def main_view(request):
    return render(request, 'nlpapp/main.html')

def ruf_view(request):
    return render(request, 'nlpapp/ruf.html')

import os
from django.shortcuts import render
from django.http import FileResponse
from django.conf import settings
from .utils import extract_frames, recreate_video


def home(request):
    """Render the main page"""
    return render(request, "nlpapp/index.html")


import os
import torch
from django.conf import settings
from django.shortcuts import render
from django.http import FileResponse
from .video_utils import extract_frames, recreate_video   # assuming your utils here

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def upload_video(request):
    """Handle video upload and style processing"""
    if request.method == "POST":
        video = request.FILES.get("video")
        style = request.POST.get("style")

        if not video or not style:
            return render(request, "nlpapp/index.html", {"error": "Please upload a video and choose a style."})

        # Create upload folder if not exists
        os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(settings.OUTPUT_FOLDER, exist_ok=True)

        # Save uploaded video
        upload_path = os.path.join(settings.UPLOAD_FOLDER, video.name)
        with open(upload_path, "wb+") as f:
            for chunk in video.chunks():
                f.write(chunk)

        # Extract frames (returns list of frame file paths)
        frame_dir = os.path.join(settings.UPLOAD_FOLDER, "frames")
        frames, fps = extract_frames(upload_path, frame_dir)

        # ✅ Process frames in batches to prevent memory overflow
        output_path = recreate_video_optimized(frames, fps, style, settings.OUTPUT_FOLDER)

        # Send back final video file
        return FileResponse(open(output_path, "rb"), as_attachment=True, filename=f"styled_{style}.mp4")

    # Default GET
    return render(request, "nlpapp/index.html")

def recreate_video_optimized(frames, fps, style, output_folder):
    """
    Applies style to frames in batches to avoid memory overflow,
    while keeping high video clarity and resolution.
    """
    import cv2
    import gc
    import torch
    import numpy as np
    from .model_loader import load_style_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_style_model(style).to(device)
    model.eval()

    styled_frames = []
    temp_output_dir = os.path.join(output_folder, "temp_frames")
    os.makedirs(temp_output_dir, exist_ok=True)

    batch_size = 8  # small batch to control GPU memory
    total_frames = len(frames)

    # ✅ Different resolution settings based on style type
    style_resolutions = {
        "cinematic": 1080,
        "cartoon": 960,
        "anime": 720,
        "artist": 1080
    }

    max_side = style_resolutions.get(style.lower(), 1080)

    with torch.no_grad():
        for i in range(0, total_frames, batch_size):
            batch = frames[i:i + batch_size]
            tensors = []
            original_sizes = []

            # ✅ Load & upscale if needed
            for frame_path in batch:
                img = cv2.imread(frame_path)
                height, width = img.shape[:2]
                original_sizes.append((width, height))

                # Keep higher resolution
                scale = max_side / max(height, width)
                new_w, new_h = int(width * scale), int(height * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

                img_tensor = torch.from_numpy(img[..., ::-1]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                tensors.append(img_tensor)

            input_batch = torch.cat(tensors).to(device)

            # Apply style
            output_batch = model(input_batch)

            # ✅ Post-process with sharpening and clarity boost
            for j, frame_tensor in enumerate(output_batch):
                styled_frame = frame_tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                styled_frame = (styled_frame * 255).astype("uint8")

                # Convert to BGR
                styled_frame = cv2.cvtColor(styled_frame, cv2.COLOR_RGB2BGR)

                # 🔹 Sharpen filter for clarity
                kernel = np.array([[0, -1, 0],
                                   [-1, 5, -1],
                                   [0, -1, 0]])
                styled_frame = cv2.filter2D(styled_frame, -1, kernel)

                out_path = os.path.join(temp_output_dir, f"frame_{i+j:05d}.jpg")
                cv2.imwrite(out_path, styled_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                styled_frames.append(out_path)

            del input_batch, output_batch, tensors
            torch.cuda.empty_cache()
            gc.collect()

    # ✅ Recreate high-quality video
    output_path = os.path.join(output_folder, f"styled_{style}.mp4")
    frame_example = cv2.imread(styled_frames[0])
    height, width, _ = frame_example.shape

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    for frame_path in styled_frames:
        frame = cv2.imread(frame_path)
        out.write(frame)
    out.release()

    return output_path


import os
import uuid
from django.core.files.storage import FileSystemStorage
from django.shortcuts import render
from nlpapp import imagerecognise


def image_analyze(request):
    context = {}
    image_url = None
    if request.method == 'POST' and request.FILES.get('image'):
        image = request.FILES['image']
        fs = FileSystemStorage(location='static/images/')
        filename = fs.save(f"{uuid.uuid4()}_{image.name}", image)
        image_path = os.path.join('static/images/', filename)

        detection_output = imagerecognise.run_detection(image_path)
        if "error" in detection_output:
            context['error'] = detection_output["error"]
            image_url = '/static/images/' + filename
        else:
            context['results'] = detection_output["results"]

            # Use annotated image url if available, fallback to uploaded
            annotated_image_url = detection_output.get("annotated_image", None)
            if annotated_image_url:
                # Ensure path starts with /static or to correct base
                if annotated_image_url.startswith("static/"):
                    annotated_image_url = '/' + annotated_image_url.replace("\\", "/")
                image_url = annotated_image_url
            else:
                image_url = '/static/images/' + filename

    return render(request, 'nlpapp/analyze.html', {**context, 'image_url':image_url})



