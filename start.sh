#!/bin/bash

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

clear

echo -e "${BLUE}╔════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║          STOCK&ROLL LAUNCHER            ║${NC}"
echo -e "${BLUE}║   AI Stock Predictions for India       ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════╝${NC}"
echo ""

cd /Users/evaaa/Desktop/Stock\&Roll

# Set up environment
export LDFLAGS="-L/opt/homebrew/opt/libomp/lib"
export CPPFLAGS="-I/opt/homebrew/opt/libomp/include"

echo -e "${YELLOW}Starting services...${NC}"
echo ""

# Start Backend
echo -e "${BLUE}[1/2] Starting Backend API (Port 8000)...${NC}"
./venv/bin/python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 > backend.log 2>&1 &
BACKEND_PID=$!
echo -e "${GREEN}✓ Backend started (PID: $BACKEND_PID)${NC}"
sleep 2

# Check if backend is running
if ps -p $BACKEND_PID > /dev/null; then
    echo -e "${GREEN}✓ Backend is running${NC}"
else
    echo -e "${RED}✗ Backend failed to start. Check backend.log${NC}"
    exit 1
fi

echo ""

# Start Frontend
echo -e "${BLUE}[2/2] Starting Frontend Website (Port 5173)...${NC}"
cd frontend
npm run dev > frontend.log 2>&1 &
FRONTEND_PID=$!
echo -e "${GREEN}✓ Frontend started (PID: $FRONTEND_PID)${NC}"
sleep 3

echo ""
echo -e "${GREEN}════════════════════════════════════════${NC}"
echo -e "${GREEN}✓ ALL SERVICES STARTED${NC}"
echo -e "${GREEN}════════════════════════════════════════${NC}"
echo ""
echo -e "${BLUE}📍 OPEN YOUR BROWSER:${NC}"
echo -e "${YELLOW}   http://localhost:5173${NC}"
echo ""
echo -e "${BLUE}📊 API Documentation:${NC}"
echo -e "${YELLOW}   http://localhost:8000/docs${NC}"
echo ""
echo -e "${BLUE}📝 Backend PID: ${GREEN}$BACKEND_PID${NC}"
echo -e "${BLUE}📝 Frontend PID: ${GREEN}$FRONTEND_PID${NC}"
echo ""
echo -e "${BLUE}To stop services, press Ctrl+C${NC}"
echo ""

# Keep script running and handle cleanup
trap "echo ''; echo -e '${YELLOW}Stopping services...${NC}'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo -e '${GREEN}✓ Services stopped${NC}'; exit 0" SIGINT SIGTERM

while true; do
    sleep 1
done
