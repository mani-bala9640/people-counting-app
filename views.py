from django.shortcuts import render


def index(request):
    return render(request, 'index.html', {})


def UserLogin(request):
    return render(request, 'UserLogin.html', {})


def UserRegister(request):
    
    return render(request, 'UserRegistrations.html')