from dotenv import load_dotenv
from pathlib import Path

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

from fastapi import FastAPI, APIRouter, HTTPException, Request, Response, UploadFile, File, Query
from fastapi.responses import StreamingResponse
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, Field, EmailStr
from typing import List, Optional
from datetime import datetime, timezone, timedelta
from bson import ObjectId
import os, logging, uuid, bcrypt, jwt, secrets, requests, io
from emergentintegrations.payments.stripe.checkout import StripeCheckout, CheckoutSessionRequest
from emergentintegrations.llm.chat import LlmChat, UserMessage
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail

mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

app = FastAPI()
api_router = APIRouter(prefix="/api")
JWT_ALGORITHM = "HS256"

# ─── Object Storage ───
STORAGE_URL = "https://integrations.emergentagent.com/objstore/api/v1/storage"
APP_NAME = "givinghope"
storage_key = None

def init_storage():
    global storage_key
    if storage_key:
        return storage_key
    resp = requests.post(f"{STORAGE_URL}/init", json={"emergent_key": os.environ.get("EMERGENT_LLM_KEY")}, timeout=30)
    resp.raise_for_status()
    storage_key = resp.json()["storage_key"]
    return storage_key

def put_object(path, data, content_type):
    key = init_storage()
    resp = requests.put(f"{STORAGE_URL}/objects/{path}", headers={"X-Storage-Key": key, "Content-Type": content_type}, data=data, timeout=120)
    resp.raise_for_status()
    return resp.json()

def get_object(path):
    key = init_storage()
    resp = requests.get(f"{STORAGE_URL}/objects/{path}", headers={"X-Storage-Key": key}, timeout=60)
    resp.raise_for_status()
    return resp.content, resp.headers.get("Content-Type", "application/octet-stream")

# ─── Auth Helpers ───
def _is_https():
    return os.environ.get("FRONTEND_URL", "").startswith("https://")

def hash_password(password):
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def verify_password(plain, hashed):
    return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))

def get_jwt_secret():
    return os.environ["JWT_SECRET"]

def create_access_token(user_id, email, role):
    return jwt.encode({"sub": user_id, "email": email, "role": role, "exp": datetime.now(timezone.utc) + timedelta(minutes=15), "type": "access"}, get_jwt_secret(), algorithm=JWT_ALGORITHM)

def create_refresh_token(user_id):
    return jwt.encode({"sub": user_id, "exp": datetime.now(timezone.utc) + timedelta(days=7), "type": "refresh"}, get_jwt_secret(), algorithm=JWT_ALGORITHM)

def set_auth_cookies(response, access_token, refresh_token):
    secure = _is_https()
    samesite = "none" if secure else "lax"
    response.set_cookie(key="access_token", value=access_token, httponly=True, secure=secure, samesite=samesite, max_age=900, path="/")
    response.set_cookie(key="refresh_token", value=refresh_token, httponly=True, secure=secure, samesite=samesite, max_age=604800, path="/")

async def get_current_user(request):
    token = request.cookies.get("access_token")
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=[JWT_ALGORITHM])
        if payload.get("type") != "access":
            raise HTTPException(status_code=401, detail="Invalid token type")
        user = await db.users.find_one({"_id": ObjectId(payload["sub"])})
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        user["_id"] = str(user["_id"])
        user.pop("password_hash", None)
        return user
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

async def require_admin(request):
    user = await get_current_user(request)
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user

# ─── Models ───
class UserRegister(BaseModel):
    email: EmailStr
    password: str
    name: str
    role: str = Field(..., pattern="^(parent|clinician|admin)$")

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class BookingCreate(BaseModel):
    availability: List[str]
    availability_other: Optional[str] = None
    patient_name: str
    patient_dob: str
    patient_gender: str
    guardian_name: Optional[str] = None
    legal_address: str
    phone: str
    email: str
    insured_name: str
    insured_dob: str
    insured_gender: str
    intake_reason: str
    referral_source: str
    insurance_front_path: Optional[str] = None
    insurance_back_path: Optional[str] = None
    additional_notes: Optional[str] = None

class ContactFormCreate(BaseModel):
    name: str
    email: EmailStr
    phone: Optional[str] = None
    subject: str
    message: str

class EmailSubscribe(BaseModel):
    email: EmailStr
    subscriber_type: str = Field(..., pattern="^(parent|clinician)$")
    name: Optional[str] = None

class AppLeadCreate(BaseModel):
    email: EmailStr
    name: Optional[str] = None
    phone: Optional[str] = None
    source: Optional[str] = None

class BlogPostCreate(BaseModel):
    title: str
    excerpt: str
    content: str
    category: str
    image_url: Optional[str] = None
    published: bool = True

class ChatMessage(BaseModel):
    message: str
    session_id: Optional[str] = None

class CourseCreate(BaseModel):
    title: str
    description: str
    price: float
    curriculum: List[str]
    start_date: datetime

class ProductCreate(BaseModel):
    title: str
    description: str
    price: float
    category: str
    image_url: Optional[str] = None

class ForgotPasswordRequest(BaseModel):
    email: EmailStr

class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str

class BlogCommentCreate(BaseModel):
    content: str
    author_name: Optional[str] = None

# ─── Auth Routes ───
@api_router.post("/auth/register")
async def register(user: UserRegister, response: Response):
    email_lower = user.email.lower()
    existing = await db.users.find_one({"email": email_lower})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    hashed = hash_password(user.password)
    user_doc = {"email": email_lower, "password_hash": hashed, "name": user.name, "role": user.role, "created_at": datetime.now(timezone.utc)}
    result = await db.users.insert_one(user_doc)
    user_id = str(result.inserted_id)
    set_auth_cookies(response, create_access_token(user_id, email_lower, user.role), create_refresh_token(user_id))
    return {"_id": user_id, "email": email_lower, "name": user.name, "role": user.role, "created_at": user_doc["created_at"]}

@api_router.post("/auth/login")
async def login(user: UserLogin, response: Response):
    email_lower = user.email.lower()
    user_doc = await db.users.find_one({"email": email_lower})
    if not user_doc or not verify_password(user.password, user_doc["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    user_id = str(user_doc["_id"])
    set_auth_cookies(response, create_access_token(user_id, email_lower, user_doc["role"]), create_refresh_token(user_id))
    return {"_id": user_id, "email": email_lower, "name": user_doc["name"], "role": user_doc["role"], "created_at": user_doc["created_at"]}

@api_router.post("/auth/logout")
async def logout(response: Response):
    response.delete_cookie("access_token")
    response.delete_cookie("refresh_token")
    return {"message": "Logged out"}

@api_router.get("/auth/me")
async def get_me(request: Request):
    return await get_current_user(request)

@api_router.post("/auth/refresh")
async def refresh_token(request: Request, response: Response):
    token = request.cookies.get("refresh_token")
    if not token:
        raise HTTPException(status_code=401, detail="Refresh token not found")
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=[JWT_ALGORITHM])
        if payload.get("type") != "refresh":
            raise HTTPException(status_code=401, detail="Invalid token type")
        user = await db.users.find_one({"_id": ObjectId(payload["sub"])})
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        user_id = str(user["_id"])
        secure = _is_https()
        samesite = "none" if secure else "lax"
        response.set_cookie(key="access_token", value=create_access_token(user_id, user["email"], user["role"]), httponly=True, secure=secure, samesite=samesite, max_age=900, path="/")
        return {"message": "Token refreshed"}
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Refresh token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid refresh token")

# ─── File Upload ───
@api_router.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):
    user = await get_current_user(request)
    ext = file.filename.split(".")[-1] if "." in file.filename else "bin"
    allowed = ["pdf", "doc", "docx", "jpg", "jpeg", "png", "gif", "mp4", "webm", "mov"]
    if ext.lower() not in allowed:
        raise HTTPException(status_code=400, detail=f"File type .{ext} not allowed")
    data = await file.read()
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 50MB)")
    path = f"{APP_NAME}/uploads/{user['_id']}/{uuid.uuid4()}.{ext}"
    result = put_object(path, data, file.content_type or "application/octet-stream")
    file_doc = {"id": str(uuid.uuid4()), "storage_path": result["path"], "original_filename": file.filename, "content_type": file.content_type, "size": result.get("size", len(data)), "uploaded_by": user["_id"], "created_at": datetime.now(timezone.utc)}
    await db.files.insert_one(file_doc)
    file_doc.pop("_id", None)
    return {"path": result["path"], "file_id": file_doc["id"], "filename": file.filename}

@api_router.get("/files/{path:path}")
async def download_file(path: str, request: Request):
    try:
        data, content_type = get_object(path)
        return Response(content=data, media_type=content_type)
    except Exception:
        raise HTTPException(status_code=404, detail="File not found")

# ─── Bookings ───
@api_router.post("/bookings")
async def create_booking(booking: BookingCreate, request: Request):
    user = await get_current_user(request)
    booking_doc = {
        "id": str(uuid.uuid4()), "user_id": user["_id"], "status": "pending",
        "availability": booking.availability, "availability_other": booking.availability_other,
        "patient_name": booking.patient_name, "patient_dob": booking.patient_dob, "patient_gender": booking.patient_gender,
        "guardian_name": booking.guardian_name, "legal_address": booking.legal_address,
        "phone": booking.phone, "email": booking.email,
        "insured_name": booking.insured_name, "insured_dob": booking.insured_dob, "insured_gender": booking.insured_gender,
        "intake_reason": booking.intake_reason, "referral_source": booking.referral_source,
        "insurance_front_path": booking.insurance_front_path, "insurance_back_path": booking.insurance_back_path,
        "additional_notes": booking.additional_notes,
        "created_at": datetime.now(timezone.utc),
    }
    await db.bookings.insert_one(booking_doc)
    booking_doc.pop("_id", None)
    return booking_doc

@api_router.get("/bookings")
async def get_bookings(request: Request):
    user = await get_current_user(request)
    query = {} if user["role"] == "admin" else {"user_id": user["_id"]}
    return await db.bookings.find(query, {"_id": 0}).sort("created_at", -1).to_list(1000)

# ─── Courses ───
@api_router.get("/courses")
async def get_courses():
    return await db.courses.find({}, {"_id": 0}).to_list(1000)

@api_router.get("/courses/{course_id}")
async def get_course(course_id: str):
    course = await db.courses.find_one({"id": course_id}, {"_id": 0})
    if not course:
        raise HTTPException(status_code=404, detail="Not found")
    return course

@api_router.post("/courses")
async def create_course(course: CourseCreate, request: Request):
    user = await get_current_user(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    doc = {"id": str(uuid.uuid4()), "title": course.title, "description": course.description, "price": course.price, "curriculum": course.curriculum, "start_date": course.start_date, "enrolled_count": 0, "lessons": [], "cover_image": None}
    await db.courses.insert_one(doc)
    doc.pop("_id", None)
    await notify_subscribers("Training Course", course.title, course.description, "/training")
    return doc

@api_router.post("/courses/enroll")
async def enroll_course(request: Request):
    user = await get_current_user(request)
    body = await request.json()
    course_id = body.get("course_id")
    existing = await db.course_enrollments.find_one({"user_id": user["_id"], "course_id": course_id})
    if existing:
        raise HTTPException(status_code=400, detail="Already enrolled")
    doc = {"id": str(uuid.uuid4()), "user_id": user["_id"], "course_id": course_id, "enrolled_at": datetime.now(timezone.utc), "payment_status": "paid"}
    await db.course_enrollments.insert_one(doc)
    doc.pop("_id", None)
    await db.courses.update_one({"id": course_id}, {"$inc": {"enrolled_count": 1}})
    return doc

@api_router.get("/courses/{course_id}/enrolled")
async def check_enrollment(course_id: str, request: Request):
    user = await get_current_user(request)
    enrollment = await db.course_enrollments.find_one({"user_id": user["_id"], "course_id": course_id})
    return {"enrolled": enrollment is not None, "payment_status": enrollment.get("payment_status") if enrollment else None}

@api_router.post("/admin/courses/{course_id}/lesson")
async def admin_add_lesson(course_id: str, request: Request):
    await require_admin(request)
    body = await request.json()
    lesson = {"id": str(uuid.uuid4()), "title": body.get("title", ""), "description": body.get("description", ""), "video_path": body.get("video_path"), "duration": body.get("duration", ""), "order": body.get("order", 0)}
    await db.courses.update_one({"id": course_id}, {"$push": {"lessons": lesson}})
    return lesson

@api_router.delete("/admin/courses/{course_id}/lesson/{lesson_id}")
async def admin_delete_lesson(course_id: str, lesson_id: str, request: Request):
    await require_admin(request)
    await db.courses.update_one({"id": course_id}, {"$pull": {"lessons": {"id": lesson_id}}})
    return {"message": "Deleted"}

@api_router.patch("/admin/courses/{course_id}")
async def admin_update_course(course_id: str, request: Request):
    await require_admin(request)
    body = await request.json()
    update = {k: body[k] for k in ["title", "description", "price", "cover_image", "curriculum", "start_date"] if k in body}
    if update:
        await db.courses.update_one({"id": course_id}, {"$set": update})
    return {"message": "Updated"}

# ─── Products ───
@api_router.get("/products")
async def get_products():
    return await db.products.find({}, {"_id": 0}).to_list(1000)

@api_router.get("/products/{product_id}")
async def get_product(product_id: str):
    product = await db.products.find_one({"id": product_id}, {"_id": 0})
    if not product:
        raise HTTPException(status_code=404, detail="Not found")
    return product

@api_router.post("/products")
async def create_product(product: ProductCreate, request: Request):
    user = await get_current_user(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    doc = {"id": str(uuid.uuid4()), "title": product.title, "description": product.description, "price": product.price, "category": product.category, "image_url": product.image_url, "cover_image_path": None, "pdf_path": None}
    await db.products.insert_one(doc)
    doc.pop("_id", None)
    await notify_subscribers("Digital Resource", product.title, product.description, "/shop")
    return doc

@api_router.patch("/admin/products/{product_id}")
async def admin_update_product(product_id: str, request: Request):
    await require_admin(request)
    body = await request.json()
    update = {k: body[k] for k in ["title", "description", "price", "category", "image_url", "cover_image_path", "pdf_path"] if k in body}
    if update:
        await db.products.update_one({"id": product_id}, {"$set": update})
    return {"message": "Updated"}

@api_router.get("/products/{product_id}/read")
async def read_product_pdf(product_id: str, request: Request):
    user = await get_current_user(request)
    product = await db.products.find_one({"id": product_id})
    if not product or not product.get("pdf_path"):
        raise HTTPException(status_code=404, detail="PDF not found")
    purchase = await db.payment_transactions.find_one({"user_id": user["_id"], "item_id": product_id, "payment_status": "paid"})
    if not purchase and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Purchase required to read")
    data, ct = get_object(product["pdf_path"])
    return Response(content=data, media_type="application/pdf", headers={"Content-Disposition": "inline", "X-Content-Type-Options": "nosniff"})

# ─── Blog ───
@api_router.get("/blog")
async def get_blog_posts(category: Optional[str] = None):
    query = {"published": True}
    if category and category != "all":
        query["category"] = category
    return await db.blog_posts.find(query, {"_id": 0}).sort("created_at", -1).to_list(100)

@api_router.get("/blog/{post_id}")
async def get_blog_post(post_id: str):
    post = await db.blog_posts.find_one({"id": post_id}, {"_id": 0})
    if not post:
        raise HTTPException(status_code=404, detail="Not found")
    return post

@api_router.get("/blog-categories")
async def get_blog_categories():
    return await db.blog_posts.distinct("category", {"published": True})

@api_router.post("/blog/{post_id}/like")
async def like_blog_post(post_id: str):
    result = await db.blog_posts.update_one({"id": post_id}, {"$inc": {"likes": 1}})
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail="Not found")
    return {"message": "Liked"}

@api_router.post("/blog/{post_id}/comment")
async def comment_blog_post(post_id: str, comment: BlogCommentCreate):
    post = await db.blog_posts.find_one({"id": post_id})
    if not post:
        raise HTTPException(status_code=404, detail="Not found")
    comment_doc = {"id": str(uuid.uuid4()), "content": comment.content, "author_name": comment.author_name or "Anonymous", "created_at": datetime.now(timezone.utc).isoformat()}
    await db.blog_posts.update_one({"id": post_id}, {"$push": {"comments": comment_doc}})
    return comment_doc

@api_router.get("/blog/{post_id}/comments")
async def get_blog_comments(post_id: str):
    post = await db.blog_posts.find_one({"id": post_id}, {"_id": 0, "comments": 1})
    if not post:
        raise HTTPException(status_code=404, detail="Not found")
    return post.get("comments", [])

# ─── Contact, Email, App Leads ───
@api_router.post("/contact")
async def create_contact(contact: ContactFormCreate):
    doc = {"id": str(uuid.uuid4()), "name": contact.name, "email": contact.email.lower(), "phone": contact.phone, "subject": contact.subject, "message": contact.message, "status": "new", "created_at": datetime.now(timezone.utc)}
    await db.contacts.insert_one(doc)
    doc.pop("_id", None)
    return {"message": "Thank you! We'll get back to you soon."}

@api_router.post("/email-subscribe")
async def email_subscribe(sub: EmailSubscribe):
    existing = await db.email_subscribers.find_one({"email": sub.email.lower()})
    if existing:
        return {"message": "Already subscribed"}
    doc = {"id": str(uuid.uuid4()), "email": sub.email.lower(), "subscriber_type": sub.subscriber_type, "name": sub.name, "subscribed_at": datetime.now(timezone.utc)}
    await db.email_subscribers.insert_one(doc)
    doc.pop("_id", None)
    return {"message": "Subscribed!"}

@api_router.post("/app-leads")
async def create_app_lead(lead: AppLeadCreate):
    doc = {"id": str(uuid.uuid4()), "email": lead.email.lower(), "name": lead.name, "phone": lead.phone, "source": lead.source or "website", "created_at": datetime.now(timezone.utc)}
    await db.app_leads.insert_one(doc)
    doc.pop("_id", None)
    return {"message": "Thank you!"}

# ─── Payments ───
@api_router.post("/payments/create-checkout")
async def create_checkout(request: Request, origin_url: str, item_type: str, item_id: str):
    user = await get_current_user(request)
    if item_type == "course":
        item = await db.courses.find_one({"id": item_id})
    elif item_type == "product":
        item = await db.products.find_one({"id": item_id})
    else:
        raise HTTPException(status_code=400, detail="Invalid item type")
    if not item:
        raise HTTPException(status_code=404, detail="Not found")
    amount = float(item["price"])
    metadata = {"user_id": user["_id"], "item_type": item_type, "item_id": item_id}
    stripe_checkout = StripeCheckout(api_key=os.environ["STRIPE_API_KEY"], webhook_url=f"{str(request.base_url)}api/webhook/stripe")
    session = await stripe_checkout.create_checkout_session(CheckoutSessionRequest(amount=amount, currency="usd", success_url=f"{origin_url}/payment-success?session_id={{CHECKOUT_SESSION_ID}}", cancel_url=f"{origin_url}/payment-cancel", metadata=metadata))
    doc = {"id": str(uuid.uuid4()), "session_id": session.session_id, "user_id": user["_id"], "amount": amount, "currency": "usd", "item_type": item_type, "item_id": item_id, "payment_status": "pending", "created_at": datetime.now(timezone.utc)}
    await db.payment_transactions.insert_one(doc)
    return {"url": session.url, "session_id": session.session_id}

@api_router.get("/payments/checkout-status/{session_id}")
async def get_checkout_status(session_id: str, request: Request):
    user = await get_current_user(request)
    stripe_checkout = StripeCheckout(api_key=os.environ["STRIPE_API_KEY"], webhook_url=f"{str(request.base_url)}api/webhook/stripe")
    status = await stripe_checkout.get_checkout_status(session_id)
    if status.payment_status == "paid":
        await db.payment_transactions.update_one({"session_id": session_id}, {"$set": {"payment_status": "paid"}})
    return status

# ─── Chat ───
SYSTEM_PROMPT = """You are the Giving Hope LLC support assistant. You help patients, parents, and clinicians with questions and booking evaluations.

KEY INFORMATION:
- Services: Outpatient Mental Health (all ages), Medication Management, Therapy, Substance Use (OP/IOP), Play Therapy, Autism/Neuropsych Evaluations, ABA Therapy, Neurofeedback
- Phone: (410) 505-8875 | Fax: (410) 988-3619 | Email: admin@givinghopes.com
- Locations: MD (Lutherville HQ: 1301 York Rd Ste 800 #1205, Lutherville MD 21093; Hagerstown: 33 W Franklin St Ste 100), DC (1763 Columbia Rd NW #1007, Washington DC 20009, (202) 314-2806), MN (7900 International Dr Suite 300 #7022, Bloomington MN 55425, (952) 213-4244), VA (950 N Washington St 3rd Flr #2005, Alexandria VA 22314, (703) 337-1772)
- Booking: https://headway.co/providers/sweetie-doychinov or call (410) 505-8875
- Insurance: Medicare, Aetna, Cigna, Tricare East, BCBS CareFirst, Medicaid, United HealthCare, BCBS, Priority Partners
- IFEELINCOLOR App: iOS App Store & Google Play - emotional wellness tracking
- Training: Autism Diagnosis, Neuropsych Evaluation, Insurance Billing
- Intake Reasons: Psychological Assessment, Developmental Assessment, Neuropsychological Assessment, Neurofeedback/Brain Mapping, Psychiatric Assessment, Individual Therapy, Couples/Marriage Therapy, ABA Therapy, Neurofeedback (Ongoing), Parent Management Training, Group Therapy, Executive Functioning Treatment, Feelings App Consultation, Forensic (Custody) Assessment, Test Preparation, Clinician Training, Other
- Referral Sources: Parent, Primary Doctor, NYC DOE, Word of Mouth, Grace Baptist Church, Dole Center, S.W.I.M., Intellectus Prep Charter School, Social Media, Other

FORM-FILLING HELP:
When a user wants to book an evaluation, guide them step by step through the form:
1. Ask about availability (Mornings/Afternoons/Evenings/Weekends/Flexible)
2. Patient info: full name, date of birth, gender (Male/Female), guardian name if minor, legal address, phone, email
3. Insurance: primary insured name, DOB, gender
4. Intake reason (offer the options above)
5. Referral source (offer the options above)
6. Remind them they'll need to upload insurance card (front/back) on the form

Collect info conversationally - don't ask everything at once. Confirm each piece. When done, tell them to go to "Book Evaluation" page and fill in the collected details, or direct them to call (410) 505-8875.

ESCALATION: If you cannot answer a question or the user asks for something beyond your knowledge, respond with EXACTLY this format at the end of your message: [ESCALATE: brief description of the question]. This will automatically email the admin team.

RULES: Be warm and professional. Keep responses concise (2-3 sentences). For emergencies: call 911 or 988 Suicide & Crisis Lifeline."""

@api_router.post("/chat")
async def chat_endpoint(msg: ChatMessage):
    session_id = msg.session_id or str(uuid.uuid4())
    chat = LlmChat(api_key=os.environ.get("EMERGENT_LLM_KEY"), session_id=session_id, system_message=SYSTEM_PROMPT).with_model("gemini", "gemini-2.5-flash")
    history = await db.chat_history.find({"session_id": session_id}, {"_id": 0}).sort("created_at", 1).to_list(20)
    for h in history:
        chat.messages.append({"role": h["role"], "content": h["content"]})
    response = await chat.send_message(UserMessage(text=msg.message))
    now = datetime.now(timezone.utc)
    await db.chat_history.insert_many([
        {"session_id": session_id, "role": "user", "content": msg.message, "created_at": now},
        {"session_id": session_id, "role": "assistant", "content": response, "created_at": now + timedelta(milliseconds=1)},
    ])
    
    # Check for escalation
    if "[ESCALATE:" in response:
        try:
            escalation_text = response.split("[ESCALATE:")[1].split("]")[0].strip()
            admin_email = os.environ.get("ADMIN_EMAIL", "admin@givinghope.com")
            await send_notification_email(
                admin_email,
                f"Support Escalation: {escalation_text}",
                f"""<div style="font-family:sans-serif;max-width:600px;margin:0 auto;padding:20px">
                <div style="background:#EF4444;padding:20px;border-radius:16px 16px 0 0;text-align:center">
                  <h2 style="color:white;margin:0">Support Escalation</h2>
                </div>
                <div style="background:#fff;padding:24px;border:1px solid #e2e8f0;border-top:none">
                  <p style="color:#475569;font-size:14px"><strong>User Question:</strong> {msg.message}</p>
                  <p style="color:#475569;font-size:14px"><strong>Escalation Reason:</strong> {escalation_text}</p>
                  <p style="color:#475569;font-size:14px"><strong>Session ID:</strong> {session_id}</p>
                  <p style="color:#94a3b8;font-size:12px;margin-top:16px">Please follow up with this user.</p>
                </div></div>"""
            )
            response = response.replace(f"[ESCALATE: {escalation_text}]", "").strip()
            response += "\n\nI've forwarded your question to our admin team. They'll reach out to you shortly. You can also call us at (410) 505-8875 or email admin@givinghopes.com."
        except Exception:
            pass
    
    return {"response": response, "session_id": session_id}

# ─── Admin Endpoints ───
@api_router.get("/admin/stats")
async def admin_stats(request: Request):
    await require_admin(request)
    return {
        "bookings": await db.bookings.count_documents({}),
        "courses": await db.courses.count_documents({}),
        "products": await db.products.count_documents({}),
        "contacts": await db.contacts.count_documents({}),
        "app_leads": await db.app_leads.count_documents({}),
        "subscribers": await db.email_subscribers.count_documents({}),
        "pending_bookings": await db.bookings.count_documents({"status": "pending"}),
        "blog_posts": await db.blog_posts.count_documents({}),
    }

@api_router.get("/admin/bookings")
async def admin_get_bookings(request: Request):
    await require_admin(request)
    return await db.bookings.find({}, {"_id": 0}).sort("created_at", -1).to_list(1000)

@api_router.patch("/admin/bookings/{booking_id}/status")
async def admin_update_booking_status(booking_id: str, request: Request):
    await require_admin(request)
    body = await request.json()
    new_status = body.get("status")
    if new_status not in ("pending", "confirmed", "completed", "cancelled"):
        raise HTTPException(status_code=400, detail="Invalid status")
    result = await db.bookings.update_one({"id": booking_id}, {"$set": {"status": new_status}})
    if result.modified_count == 0:
        raise HTTPException(status_code=404, detail="Not found")
    return {"message": "Updated"}

@api_router.get("/admin/contacts")
async def admin_get_contacts(request: Request):
    await require_admin(request)
    return await db.contacts.find({}, {"_id": 0}).sort("created_at", -1).to_list(1000)

@api_router.get("/admin/app-leads")
async def admin_get_app_leads(request: Request):
    await require_admin(request)
    return await db.app_leads.find({}, {"_id": 0}).sort("created_at", -1).to_list(1000)

@api_router.get("/admin/subscribers")
async def admin_get_subscribers(request: Request):
    await require_admin(request)
    return await db.email_subscribers.find({}, {"_id": 0}).sort("subscribed_at", -1).to_list(1000)

@api_router.get("/admin/blog")
async def admin_get_blog(request: Request):
    await require_admin(request)
    return await db.blog_posts.find({}, {"_id": 0}).sort("created_at", -1).to_list(100)

@api_router.post("/admin/blog")
async def admin_create_blog(post: BlogPostCreate, request: Request):
    await require_admin(request)
    doc = {"id": str(uuid.uuid4()), "title": post.title, "excerpt": post.excerpt, "content": post.content, "category": post.category, "image_url": post.image_url, "published": post.published, "likes": 0, "comments": [], "created_at": datetime.now(timezone.utc)}
    await db.blog_posts.insert_one(doc)
    doc.pop("_id", None)
    if post.published:
        await notify_subscribers("Blog Post", post.title, post.excerpt, "/blog")
    return doc

@api_router.patch("/admin/blog/{post_id}")
async def admin_update_blog(post_id: str, request: Request):
    await require_admin(request)
    body = await request.json()
    update = {k: body[k] for k in ["title", "excerpt", "content", "category", "image_url", "published"] if k in body}
    if not update:
        raise HTTPException(status_code=400, detail="Nothing to update")
    await db.blog_posts.update_one({"id": post_id}, {"$set": update})
    return {"message": "Updated"}

@api_router.delete("/admin/blog/{post_id}")
async def admin_delete_blog(post_id: str, request: Request):
    await require_admin(request)
    await db.blog_posts.delete_one({"id": post_id})
    return {"message": "Deleted"}

@api_router.delete("/admin/courses/{course_id}")
async def admin_delete_course(course_id: str, request: Request):
    await require_admin(request)
    await db.courses.delete_one({"id": course_id})
    return {"message": "Deleted"}

@api_router.delete("/admin/products/{product_id}")
async def admin_delete_product(product_id: str, request: Request):
    await require_admin(request)
    await db.products.delete_one({"id": product_id})
    return {"message": "Deleted"}

# ─── Notifications ───
async def send_notification_email(to_email, subject, html_content):
    """Send email notification via SendGrid. Falls back to logging if key is test."""
    try:
        sg_key = os.environ.get("SENDGRID_API_KEY", "")
        if sg_key.startswith("SG.test"):
            logging.info(f"[EMAIL] To: {to_email} | Subject: {subject}")
            return True
        sg = SendGridAPIClient(sg_key)
        message = Mail(from_email=os.environ.get("SENDER_EMAIL", "noreply@givinghope.com"), to_emails=to_email, subject=subject, html_content=html_content)
        sg.send(message)
        return True
    except Exception as e:
        logging.error(f"Email send failed: {e}")
        return False

async def notify_subscribers(event_type, title, description, link=""):
    """Notify all subscribers about new content."""
    subs = await db.email_subscribers.find({}, {"_id": 0}).to_list(5000)
    frontend_url = os.environ.get("FRONTEND_URL", "")
    full_link = f"{frontend_url}{link}" if link else frontend_url
    html = f"""
    <div style="font-family:sans-serif;max-width:600px;margin:0 auto;padding:20px">
      <div style="background:linear-gradient(135deg,#2563EB,#1d4ed8);padding:24px;border-radius:16px 16px 0 0;text-align:center">
        <h1 style="color:white;margin:0;font-size:24px">Giving Hope LLC</h1>
        <p style="color:rgba(255,255,255,0.8);margin:4px 0 0;font-size:13px">New {event_type} Alert</p>
      </div>
      <div style="background:#f8fafc;padding:24px;border:1px solid #e2e8f0;border-top:none">
        <h2 style="color:#0f172a;margin:0 0 8px;font-size:20px">{title}</h2>
        <p style="color:#475569;margin:0 0 20px;font-size:14px;line-height:1.6">{description}</p>
        <a href="{full_link}" style="display:inline-block;background:#2563EB;color:white;padding:12px 24px;border-radius:12px;text-decoration:none;font-weight:600;font-size:14px">Check it out</a>
      </div>
      <div style="text-align:center;padding:16px;color:#94a3b8;font-size:11px">
        <p>Giving Hope LLC | (410) 505-8875 | admin@givinghopes.com</p>
      </div>
    </div>"""
    for sub in subs:
        await send_notification_email(sub["email"], f"New {event_type}: {title}", html)
    notification_doc = {"id": str(uuid.uuid4()), "type": event_type, "title": title, "description": description, "link": link, "recipients": len(subs), "sent_at": datetime.now(timezone.utc)}
    await db.notifications.insert_one(notification_doc)
    return len(subs)

@api_router.post("/admin/notify-subscribers")
async def admin_notify_subscribers(request: Request):
    await require_admin(request)
    body = await request.json()
    count = await notify_subscribers(body.get("type", "Update"), body.get("title", ""), body.get("description", ""), body.get("link", ""))
    return {"message": f"Notified {count} subscribers"}

@api_router.get("/admin/notifications")
async def admin_get_notifications(request: Request):
    await require_admin(request)
    return await db.notifications.find({}, {"_id": 0}).sort("sent_at", -1).to_list(100)

async def send_booking_reminder(booking_id):
    """Zomato-style reminder for upcoming booking."""
    booking = await db.bookings.find_one({"id": booking_id})
    if not booking:
        return
    frontend_url = os.environ.get("FRONTEND_URL", "")
    html = f"""
    <div style="font-family:sans-serif;max-width:600px;margin:0 auto">
      <div style="background:#A3E635;padding:20px;border-radius:16px 16px 0 0;text-align:center">
        <h1 style="color:#0f172a;margin:0;font-size:22px">Your Appointment is Coming Up!</h1>
      </div>
      <div style="background:white;padding:24px;border:1px solid #e2e8f0;border-top:none">
        <div style="background:#f8fafc;padding:16px;border-radius:12px;margin-bottom:16px">
          <p style="margin:0;color:#475569;font-size:13px">Patient</p>
          <p style="margin:4px 0 0;color:#0f172a;font-weight:700;font-size:16px">{booking.get('patient_name', 'N/A')}</p>
        </div>
        <div style="background:#f8fafc;padding:16px;border-radius:12px;margin-bottom:16px">
          <p style="margin:0;color:#475569;font-size:13px">Service</p>
          <p style="margin:4px 0 0;color:#0f172a;font-weight:700;font-size:16px">{booking.get('intake_reason', 'Evaluation')}</p>
        </div>
        <div style="text-align:center;padding:16px 0">
          <p style="color:#475569;font-size:14px;margin:0 0 12px">Need to reschedule? Contact us:</p>
          <a href="tel:4105058875" style="color:#2563EB;font-weight:700;font-size:16px;text-decoration:none">(410) 505-8875</a>
        </div>
        <a href="{frontend_url}/dashboard" style="display:block;background:#2563EB;color:white;padding:14px;border-radius:12px;text-decoration:none;font-weight:700;font-size:14px;text-align:center">View My Appointments</a>
      </div>
      <div style="text-align:center;padding:12px;color:#94a3b8;font-size:11px">
        <p>Giving Hope LLC - Empowering Minds, Restoring Hope</p>
      </div>
    </div>"""
    email = booking.get("email")
    if email:
        await send_notification_email(email, "Reminder: Your Appointment at Giving Hope LLC", html)

@api_router.post("/admin/send-reminder/{booking_id}")
async def admin_send_reminder(booking_id: str, request: Request):
    await require_admin(request)
    await send_booking_reminder(booking_id)
    return {"message": "Reminder sent"}

# ─── App Config ───
app.include_router(api_router)

cors_origins = os.environ.get('CORS_ORIGINS', '*').split(',')
frontend_url = os.environ.get('FRONTEND_URL', '')
if frontend_url and frontend_url not in cors_origins:
    cors_origins.append(frontend_url)

app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
async def startup_event():
    await db.users.create_index("email", unique=True)
    try:
        init_storage()
        logging.info("Storage initialized")
    except Exception as e:
        logging.warning(f"Storage init deferred: {e}")

    admin_email = os.environ.get("ADMIN_EMAIL", "admin@givinghope.com")
    admin_password = os.environ.get("ADMIN_PASSWORD", "GivingHope2024!")
    existing = await db.users.find_one({"email": admin_email})
    if not existing:
        await db.users.insert_one({"email": admin_email, "password_hash": hash_password(admin_password), "name": "Admin", "role": "admin", "created_at": datetime.now(timezone.utc)})
    elif not verify_password(admin_password, existing["password_hash"]):
        await db.users.update_one({"email": admin_email}, {"$set": {"password_hash": hash_password(admin_password)}})

    for tu in [
        {"email": "parent@test.com", "password": "Parent123!", "name": "Sarah Parent", "role": "parent"},
        {"email": "clinician@test.com", "password": "Clinician123!", "name": "Dr. James Clinician", "role": "clinician"},
    ]:
        if not await db.users.find_one({"email": tu["email"]}):
            await db.users.insert_one({"email": tu["email"], "password_hash": hash_password(tu["password"]), "name": tu["name"], "role": tu["role"], "created_at": datetime.now(timezone.utc)})

    Path("/app/memory").mkdir(exist_ok=True)
    with open("/app/memory/test_credentials.md", "w") as f:
        f.write("# Test Credentials\n\n## Admin\n- Email: admin@givinghope.com\n- Password: GivingHope2024!\n\n## Parent\n- Email: parent@test.com\n- Password: Parent123!\n\n## Clinician\n- Email: clinician@test.com\n- Password: Clinician123!\n")

    # Seed blog posts
    if await db.blog_posts.count_documents({}) == 0:
        await db.blog_posts.insert_many([
            {"id": "blog-001", "title": "Understanding Autism Spectrum Disorder: A Parent's Guide", "excerpt": "Learn about the signs, diagnosis process, and what to expect when your child is being evaluated for autism.", "content": "Autism Spectrum Disorder (ASD) is a developmental condition that affects communication and behavior.\n\n## Early Signs\n- Delayed speech or language skills\n- Limited eye contact\n- Repetitive behaviors\n- Difficulty with social interactions\n\n## The Evaluation Process\nAt Giving Hope LLC, we use the gold-standard ADOS-2 protocol.\n\n## What Comes Next?\nOur team develops an individualized treatment plan.", "category": "Autism", "image_url": "https://images.unsplash.com/photo-1758273240331-745ccab011a2?crop=entropy&cs=srgb&fm=jpg&q=85&w=600", "published": True, "likes": 0, "comments": [], "created_at": datetime.now(timezone.utc) - timedelta(days=5)},
            {"id": "blog-002", "title": "5 Strategies for Managing Anxiety in Children", "excerpt": "Practical techniques parents can use to help children cope with anxiety.", "content": "Anxiety in children is more common than you think.\n\n## 1. Deep Breathing\nTeach the 4-7-8 technique.\n\n## 2. Worry Journal\nExternalize anxiety by writing it down.\n\n## 3. Gradual Exposure\nFace fears in small steps.\n\n## 4. Model Calm Behavior\nChildren learn by watching.\n\n## 5. Establish Routines\nPredictability reduces anxiety.\n\nCall (410) 505-8875 if anxiety impacts daily life.", "category": "Mental Health", "image_url": "https://images.unsplash.com/photo-1689376742380-60cbfb78b0cb?crop=entropy&cs=srgb&fm=jpg&q=85&w=600", "published": True, "likes": 0, "comments": [], "created_at": datetime.now(timezone.utc) - timedelta(days=10)},
            {"id": "blog-003", "title": "Benefits of Neuropsychological Testing", "excerpt": "How neuropsych evaluations provide crucial insights into cognitive strengths.", "content": "Neuropsychological testing provides a comprehensive picture of brain function.\n\n## What It Measures\n- Attention and concentration\n- Memory\n- Executive functioning\n- Processing speed\n\n## Who Benefits?\n- Children with learning difficulties\n- Adults with cognitive concerns\n- Those seeking ADHD evaluation", "category": "Clinical", "image_url": "https://images.unsplash.com/photo-1714976695216-fbea140efb2d?crop=entropy&cs=srgb&fm=jpg&q=85&w=600", "published": True, "likes": 0, "comments": [], "created_at": datetime.now(timezone.utc) - timedelta(days=15)},
            {"id": "blog-004", "title": "IFEELINCOLOR: Track Your Emotional Wellness", "excerpt": "Our new app helps you understand emotional patterns through color.", "content": "IFEELINCOLOR uses color psychology to track emotions.\n\n## Features\n- Daily mood check-ins\n- Personalized insights\n- Journaling prompts\n- Progress tracking\n\n## Download\n- iOS: App Store\n- Android: Google Play", "category": "App & Tech", "image_url": "https://images.unsplash.com/photo-1756136511887-5be9e418c486?crop=entropy&cs=srgb&fm=jpg&q=85&w=600", "published": True, "likes": 0, "comments": [], "created_at": datetime.now(timezone.utc) - timedelta(days=3)},
            {"id": "blog-005", "title": "Clinician Spotlight: Autism Diagnosis Training", "excerpt": "How our training programs equip the next generation of clinicians.", "content": "Our clinician training bridges the gap in autism diagnostic expertise.\n\n## Curriculum\n- DSM-5 criteria\n- ADOS-2 administration\n- Differential diagnosis\n- Cultural considerations\n- Report writing", "category": "Training", "image_url": "https://images.unsplash.com/photo-1657727534530-fcb5d2002c2a?crop=entropy&cs=srgb&fm=jpg&q=85&w=600", "published": True, "likes": 0, "comments": [], "created_at": datetime.now(timezone.utc) - timedelta(days=20)},
            {"id": "blog-006", "title": "Substance Use Recovery: Building Support", "excerpt": "How to build a strong recovery support network.", "content": "Recovery is a journey best not taken alone.\n\n## Building Support\n1. Professional Support\n2. Peer Support\n3. Family Involvement\n4. Healthy Activities\n\nContact (410) 505-8875 to learn more.", "category": "Mental Health", "image_url": "https://images.unsplash.com/photo-1740741704998-8074200ce5d6?crop=entropy&cs=srgb&fm=jpg&q=85&w=600", "published": True, "likes": 0, "comments": [], "created_at": datetime.now(timezone.utc) - timedelta(days=25)},
        ])

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
