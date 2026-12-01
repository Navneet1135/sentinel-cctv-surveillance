import os
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
django.setup()

from django.contrib.auth.models import User

admin_user = User.objects.filter(username='admin').first()
if not admin_user:
    User.objects.create_superuser('admin', 'admin@cctv.local', 'admin123', first_name='Administrator')
    print("Created superuser: admin / admin123 (email: admin@cctv.local)")
else:
    admin_user.set_password('admin123')
    admin_user.email = 'admin@cctv.local'
    admin_user.first_name = 'Administrator'
    admin_user.save()
    print("Updated superuser: admin / admin123")
