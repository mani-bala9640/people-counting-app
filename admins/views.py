from django.shortcuts import render, redirect
from django.contrib import messages
from users.models import UserRegistrationModel
from users.models import Session



def AdminLogin(request):
    if request.method == 'POST':
        username = request.POST['login_id']
        pswd = request.POST['password']
        if username == 'admin' and pswd == 'admin':
            return redirect('AdminHome') 
        messages.error(request, 'Invalid Admin Credentials')
        return render(request, 'AdminLogin.html')    
    return render(request, 'AdminLogin.html')

def AdminHome(request):
    all_users     = UserRegistrationModel.objects.all()
    total_users   = all_users.count()
    
    pending_users = all_users.filter(status='waiting').count()
    active_users  = all_users.filter(status='activated').count()
    
    total_sessions = Session.objects.count()
    if request.method == 'GET':
        id = request.GET.get('uid')
        if id:
            status = 'activated'
            print("PID = ", id, status)
            UserRegistrationModel.objects.filter(id=id).update(status=status)
            all_users = UserRegistrationModel.objects.all()
            pending_users = all_users.filter(status='waiting').count()
            active_users  = all_users.filter(status='activated').count()
            
    return render(request, 'admins/AdminHome.html',{'data':all_users, 'total_users': total_users,
        'pending_users':   pending_users,
        'active_users':    active_users,
        'total_sessions':  total_sessions,})

def RegisterUsersView(request):
    data = UserRegistrationModel.objects.all()
    return render(request,'admins/viewregisterusers.html',{'data':data})


def ActivaUsers(request):
    if request.method == 'GET':
        id = request.GET.get('uid')
        if id:
            status = 'activated'
            print("PID = ", id, status)
            UserRegistrationModel.objects.filter(id=id).update(status=status)
    return redirect('AdminHome')